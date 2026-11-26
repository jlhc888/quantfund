"""SPEC-12 portfolio construction v2: tail allocators, risk budgeting, in-solver constraints, NCO/HERC,
denoising, Black-Litterman, rebalance hygiene, sleeve Kelly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quantfund.backtest import BacktestConfig, run_backtest
from quantfund.costs import CostModel
from quantfund.data import SyntheticConfig, generate_panel
from quantfund.models.expected_returns import black_litterman, views_from_scores
from quantfund.portfolio.allocators import inverse_vol, min_variance, risk_parity
from quantfund.portfolio.construction import ConstructionConfig, scores_to_weights
from quantfund.portfolio.hierarchical import corr_distance, denoise_mp, gap_statistic_k, herc, nco
from quantfund.portfolio.hygiene import Hysteresis, apply_no_trade_band, round_to_lots, trade_band
from quantfund.portfolio.optim import (
    AllocContext,
    Infeasible,
    build_linear,
    min_cdar,
    min_cvar,
    optimize_book,
    risk_and_grad,
    risk_budget,
    risk_contributions,
)
from quantfund.portfolio.sleeves import allocate_sleeves, bootstrap_kelly
from quantfund.risk.covariance import ledoit_wolf, sample_cov
from quantfund.risk.measures import cdar, cvar_ru, evar, historical_cvar, max_drawdown, var_tail
from quantfund.signals import get_strategy

NAMES = list("abcdefgh")


def _cov(N=8, rho=0.3, seed=None):
    vol = np.linspace(0.01, 0.025, N)
    C = np.full((N, N), rho)
    np.fill_diagonal(C, 1.0)
    return pd.DataFrame(C * np.outer(vol, vol), index=NAMES[:N], columns=NAMES[:N])


def _scen(T, seed=0, df=None, cov=None):
    cov = _cov() if cov is None else cov
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(np.zeros(len(cov)), cov.to_numpy(), T)
    if df:  # fat tails: scale by a chi-square mixing variable
        X = X / np.sqrt(rng.chisquare(df, (T, 1)) / df) * np.sqrt((df - 2) / df)
    return pd.DataFrame(X + 0.0003, columns=cov.index)


# ------------------------------------------------------------------ 12.2 tail allocators
def test_ac_12_2_1_lp_objective_equals_historical_cvar():
    R = _scen(1000, df=4)
    w = min_cvar(AllocContext(cov=None, returns=R))
    r = R @ w
    assert abs(w.attrs["objective"] - cvar_ru(r)) < 1e-8
    assert abs(w.attrs["objective"] - historical_cvar(r, 0.95)) < 1e-8  # ties at VaR are generic at the optimum
    assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all()
    for other in (pd.Series(1 / 8, index=NAMES), inverse_vol(_cov())):
        assert cvar_ru(r) <= cvar_ru(R @ other) + 1e-12


def test_ac_12_2_2_gaussian_min_cvar_is_min_variance():
    """With Gaussian scenarios nothing is lost: the min-CVaR book's variance is within 1% of the minimum variance
    (amended from an L1-weight test: at T = 20k the 5% tail holds 1000 points, and its sampling noise moves weights
    along an almost flat variance valley by 0.02-0.07 L1 depending on the seed)."""
    R = _scen(20_000, seed=0)
    S = sample_cov(R)
    wc, wm = min_cvar(AllocContext(cov=None, returns=R)), min_variance(S)
    v = lambda w: float(w @ S.to_numpy() @ w)  # noqa: E731
    assert v(wc.to_numpy()) <= 1.01 * v(wm.to_numpy())
    assert np.abs(wc - wm).sum() < 0.1


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from([3.0, 5.0, 30.0]), st.sampled_from([0.01, 0.05, 0.1]))
def test_ac_12_2_3_evar_ge_cvar_ge_var(seed, df, alpha):
    r = np.random.default_rng(seed).standard_t(df, 500) * 0.01
    assert evar(r, alpha) >= cvar_ru(r, alpha) - 1e-10 >= var_tail(r, alpha) - 2e-10


def test_ac_12_2_4_min_cdar_has_lowest_cdar():
    R = _scen(800, seed=3, df=4)
    ctx = AllocContext(cov=sample_cov(R), returns=R)
    w = min_cdar(ctx)
    best = cdar(R @ w)
    assert abs(w.attrs["objective"] - best) < 1e-8
    for other in (pd.Series(1 / 8, index=NAMES), inverse_vol(ctx.cov), risk_parity(ctx.cov)):
        assert best <= cdar(R @ other) + 1e-12


def test_ac_12_2_5_min_cvar_drawdown_robustness_gate():
    """Robustness gate (not a hard win): OOS max drawdown of monthly min-CVaR (504-day scenarios, α = 5%,
    caps on) is not worse than ERC in ≥ 60% of seeds. Min-CDaR does NOT pass this gate on the generator (50%)."""
    wins = []
    for seed in range(8):
        p = generate_panel(SyntheticConfig(n_assets=20, start="2012-01-01", end="2019-12-31", seed=seed))
        r = p.field("close", adjusted=True).pct_change(fill_method=None).drop(columns="BENCH")
        o = p.field("open", adjusted=True).drop(columns="BENCH")
        y = o.shift(-2) / o.shift(-1) - 1
        rd = p.dates[504::21]
        books = {"cvar": [], "erc": []}
        for i, t in enumerate(rd[:-1]):
            win = r.loc[:t].iloc[-504:]
            names = [c for c in win.columns if win[c].notna().all()]
            ctx = AllocContext(cov=ledoit_wolf(win[names])[0], returns=win[names], bounds=(0, 0.25))
            nxt = y.loc[(y.index > t) & (y.index <= rd[i + 1]), names].fillna(0)
            books["cvar"] += list(nxt @ min_cvar(ctx))
            books["erc"] += list(nxt @ risk_parity(ctx.cov))
        wins.append(max_drawdown(pd.Series(books["cvar"])) >= max_drawdown(pd.Series(books["erc"])))
    assert np.mean(wins) >= 0.6, wins


# ------------------------------------------------------------------ 12.3 risk budgeting
def test_ac_12_3_1_mv_budget_is_risk_parity():
    cov = _cov(rho=0.2)
    w = risk_budget(AllocContext(cov=cov), rm="mv")
    assert np.abs(w - risk_parity(cov)).max() < 1e-4


@pytest.mark.parametrize("rm", ["mv", "cvar", "cdar", "evar"])
def test_ac_12_3_2_and_3_budgets_and_euler(rm):
    """Budgets met within 1e-3 (mv, evar, cvar). Historical CVaR/CDaR contributions are subgradients on a discrete
    tail set; T = 5000 scenarios are used. CDaR is amended to 3e-2: its 5% tail (250 days) is one or two
    drawdown EPISODES, so the subgradient is very coarse and exact unequal budgets are not attainable."""
    R = _scen(5000, seed=1)
    ctx = AllocContext(cov=sample_cov(R), returns=R)
    b = pd.Series([4, 3, 2, 2, 1, 1, 1, 1], index=NAMES, dtype=float)
    w = risk_budget(ctx, b, rm=rm)
    rc = risk_contributions(w, ctx, rm)
    total, _ = risk_and_grad(w.to_numpy(), ctx, rm, 0.05)
    assert np.abs(rc / total - b / b.sum()).max() < (3e-2 if rm == "cdar" else 1e-3)
    assert abs(rc.sum() - total) < 1e-6


# ------------------------------------------------------------------ 12.4 constraints in the solver
def _book_inputs(n=12, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"N{i}" for i in range(n)]
    L = rng.normal(size=(n, 3)) * 0.01
    cov = pd.DataFrame(L @ L.T + np.diag(rng.uniform(1e-4, 4e-4, n)), index=names, columns=names)
    mu = pd.Series(rng.normal(0, 0.001, n), index=names)
    expo = pd.DataFrame(rng.normal(size=(n, 2)), index=names, columns=["size", "momentum"])
    sectors = pd.Series([f"S{i % 3}" for i in range(n)], index=names)
    betas = pd.Series(rng.uniform(0.6, 1.4, n), index=names)
    return names, cov, mu, expo, sectors, betas


ROWS = [{"kind": "net", "name": "", "sign": "<=", "value": 0.05}, {"kind": "net", "name": "", "sign": ">=", "value": -0.05},
        {"kind": "factor", "name": "size", "sign": "<=", "value": 0.1},
        {"kind": "factor", "name": "size", "sign": ">=", "value": -0.1},
        {"kind": "sector", "name": "S0", "sign": "<=", "value": 0.02},
        {"kind": "sector", "name": "S0", "sign": ">=", "value": -0.02},
        {"kind": "beta", "name": "", "sign": "<=", "value": 0.05}, {"kind": "gross", "value": 1.0},
        {"kind": "asset", "name": "N3", "sign": "<=", "value": 0.0, "enabled": False}]


def test_ac_12_4_1_every_enabled_row_satisfied():
    names, cov, mu, expo, sectors, betas = _book_inputs()
    lc = build_linear(ROWS, names, expo, sectors, betas, turnover_max=0.6)
    prev = pd.Series(0.0, index=names)
    w = optimize_book(mu, cov, lc, prev, max_weight=0.15)
    assert lc.violations(w, prev, tol=1e-9) == []
    assert (w.abs() <= 0.15 + 1e-9).all() and w.abs().sum() > 0.1
    assert "asset:N3<=0" not in lc.rows  # disabled rows are not built


def test_ac_12_4_2_zero_turnover_returns_previous():
    names, cov, mu, expo, sectors, betas = _book_inputs()
    prev = pd.Series(0.0, index=names)
    prev[["N0", "N1"]] = [0.05, -0.05]
    lc = build_linear(ROWS[:2], names, turnover_max=0.0)
    pd.testing.assert_series_equal(optimize_book(mu, cov, lc, prev, max_weight=0.15), prev, check_names=False)


def test_ac_12_4_3_infeasible_names_binding_rows():
    names, cov, mu, expo, sectors, betas = _book_inputs()
    rows = [{"kind": "net", "name": "", "sign": ">=", "value": 0.5}, {"kind": "gross", "value": 0.3},
            {"kind": "factor", "name": "size", "sign": "<=", "value": 0.0}]
    with pytest.raises(Infeasible) as e:
        optimize_book(mu, cov, build_linear(rows, names, expo, sectors, betas), max_weight=0.15)
    assert {"net:>=0.5", "gross"} <= set(e.value.binding) or "net:>=0.5" in e.value.binding


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 100_000))
def test_ac_12_4_4_random_feasible_rule_sets(seed):
    names, cov, mu, expo, sectors, betas = _book_inputs(seed=seed % 7)
    rng = np.random.default_rng(seed)
    w0 = pd.Series(rng.uniform(-0.1, 0.1, len(names)), index=names)  # a known feasible point
    rows = []
    for _ in range(int(rng.integers(1, 6))):
        kind = rng.choice(["net", "factor", "sector", "beta", "asset"])
        name = {"net": "", "beta": "", "factor": rng.choice(["size", "momentum"]), "sector": rng.choice(["S0", "S1"]),
                "asset": rng.choice(names)}[kind]
        lc1 = build_linear([{"kind": kind, "name": name, "sign": "<=", "value": 0.0}], names, expo, sectors, betas)
        val = float(lc1.A[0] @ w0.to_numpy())
        sign = rng.choice(["<=", ">="])
        rows.append({"kind": kind, "name": name, "sign": sign,
                     "value": val + (abs(rng.normal(0, 0.05)) if sign == "<=" else -abs(rng.normal(0, 0.05)))})
    rows.append({"kind": "gross", "value": float(w0.abs().sum()) + 0.2})
    lc = build_linear(rows, names, expo, sectors, betas, turnover_max=float(w0.abs().sum()) + 0.3)
    w = optimize_book(mu, cov, lc, pd.Series(0.0, index=names), max_weight=0.1)
    assert lc.violations(w, pd.Series(0.0, index=names), tol=1e-9) == []


# ------------------------------------------------------------------ 12.5 hierarchical
def _block(N=24, k=4, seed=0):
    rng = np.random.default_rng(seed)
    C = np.zeros((N, N))
    s = N // k
    for i in range(k):
        C[i * s:(i + 1) * s, i * s:(i + 1) * s] = rng.uniform(0.5, 0.8)
    np.fill_diagonal(C, 1.0)
    v = rng.uniform(0.01, 0.02, N)
    names = [f"A{i}" for i in range(N)]
    return pd.DataFrame(C * np.outer(v, v), index=names, columns=names)


def test_ac_12_5_1_gap_recovers_k_and_nco_equals_global_minvar():
    cov = _block()
    assert gap_statistic_k(corr_distance(cov), max_k=8) == 4
    w = nco(AllocContext(cov=cov))
    x = np.linalg.solve(cov.to_numpy(), np.ones(len(cov)))
    assert np.abs(w.to_numpy() - x / x.sum()).max() < 1e-6


def test_ac_12_5_2_denoise_properties():
    rng = np.random.default_rng(0)
    N, T = 40, 120
    X = pd.DataFrame(rng.multivariate_normal(np.zeros(N), _block(N, 4).to_numpy(), T))
    S = sample_cov(X)
    D = denoise_mp(S, q=T / N)
    assert abs(np.trace(D) - np.trace(S)) < 1e-12 * np.trace(S) + 1e-15
    assert np.allclose(np.diag(D), np.diag(S))
    assert np.linalg.eigvalsh(D.to_numpy()).min() > 0
    assert np.linalg.cond(D.to_numpy()) < np.linalg.cond(S.to_numpy())


def test_ac_12_5_3_nco_beats_mvo_lw_out_of_sample():
    wins = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        N = 40
        St = _block(N, 4, seed).to_numpy()
        X = pd.DataFrame(rng.multivariate_normal(np.zeros(N), St, 3 * N))
        x = np.linalg.solve(ledoit_wolf(X)[0].to_numpy(), np.ones(N))
        w_lw = x / x.sum()
        w_n = nco(AllocContext(cov=sample_cov(X), returns=X)).to_numpy()
        wins += (w_n @ St @ w_n) <= (w_lw @ St @ w_lw)
    assert wins >= 7


def test_herc_long_only_and_sums_to_one():
    w = herc(AllocContext(cov=_block()))
    assert abs(w.sum() - 1) < 1e-12 and (w > 0).all()


# ------------------------------------------------------------------ 12.6 Black-Litterman
def test_ac_12_6_black_litterman():
    cov = _cov()
    w_eq = pd.Series(1 / 8, index=NAMES)
    mu0, S0 = black_litterman(cov, w_eq)
    np.testing.assert_allclose(mu0.to_numpy(), 2.5 * cov.to_numpy() @ w_eq.to_numpy())  # AC-12.6.1
    P = np.zeros((2, 8))
    P[0, 0], P[1, 1], P[1, 2] = 1, 1, -1
    Q = np.array([0.002, 0.001])
    mu, Sp = black_litterman(cov, w_eq, P, Q, Omega=np.zeros((2, 2)))
    assert np.abs(P @ mu.to_numpy() - Q).max() < 1e-8  # AC-12.6.2
    mu_inf, _ = black_litterman(cov, w_eq, P, Q, Omega=np.eye(2) * 1e12)
    assert np.abs(mu_inf - mu0).max() < 1e-9  # AC-12.6.3
    assert np.linalg.eigvalsh((Sp - cov).to_numpy()).min() > -1e-15  # AC-12.6.4
    s = pd.Series(np.arange(8.0), index=NAMES)
    P2, Q2, Om = views_from_scores(s, ic=0.05, vol=pd.Series(0.02, index=NAMES), ic_se=0.01)
    assert P2.shape == (8, 8) and Q2[-1] > 0 > Q2[0] and (np.diag(Om) > 0).all()


# ------------------------------------------------------------------ 12.7 hygiene
def test_ac_12_7_1_no_trade_band():
    """Daily score-weighted momentum book on 10 seeds: a 0.5% band never raises turnover, and net Sharpe is no
    worse in ≥ 60% of seeds. (On a monthly QUANTILE book the band barely binds — it trades whole names — and
    Sharpe differences are noise: the band is for books whose weights move continuously.)"""
    not_worse, to_ok = [], []
    for seed in range(10):
        p = generate_panel(SyntheticConfig(n_assets=30, start="2014-01-01", end="2019-12-31", seed=seed))
        scores = get_strategy("momentum_12_1")(p, {"benchmark": "BENCH"})
        rets = p.field("close", adjusted=True).pct_change()
        out = {}
        for b in (0.0, 0.005):
            cc = ConstructionConfig(mode="score_weighted", rebalance="daily", no_trade_band=b, max_weight=0.1)
            tg = scores_to_weights(scores, rets, cc, w_prev=pd.Series(0.0, index=scores.columns))
            bt = run_backtest(p, tg, BacktestConfig(cost_model=CostModel(1.0, 2.0, 0.2)))
            out[b] = (bt.returns.mean() / bt.returns.std(), bt.turnover.sum())
        not_worse.append(out[0.005][0] >= out[0.0][0])
        to_ok.append(out[0.005][1] <= out[0.0][1] + 1e-9)
    assert all(to_ok) and np.mean(not_worse) >= 0.6, not_worse


def test_band_and_lot_rounding_helpers():
    t = pd.Series({"a": 0.10, "b": 0.052, "c": -0.03})
    c = pd.Series({"a": 0.098, "b": 0.03, "c": -0.03})
    assert apply_no_trade_band(t, c, 0.005).to_dict() == {"a": 0.098, "b": 0.052, "c": -0.03}
    band = trade_band(0.0003, pd.Series({"a": 0.02, "b": 0.04}), ic=0.05, max_band=1.0)
    assert band["a"] == pytest.approx(0.3) and band["a"] > band["b"]
    assert trade_band(0.0003, pd.Series({"a": 0.02}), ic=0.05)["a"] == 0.05  # capped
    w, ok = round_to_lots(pd.Series({"a": 0.1234, "b": -0.0567}), 1e6, pd.Series({"a": 37.0, "b": 251.0}), lot=10)
    assert ok and (w.abs() <= pd.Series({"a": 0.1234, "b": 0.0567})).all()


def test_ac_12_7_2_hysteresis_changes_at_most_once_per_n():
    h = Hysteresis(theta_in=0.5, theta_out=-0.5, n=5)
    s = h.run(np.random.default_rng(0).normal(0, 1, 2000))
    flips = np.flatnonzero(s.astype(int).diff().fillna(0).to_numpy() != 0)
    assert len(flips) > 5 and np.diff(flips).min() >= 5


# ------------------------------------------------------------------ 12.8 Kelly
def test_ac_12_8_kelly():
    rng = np.random.default_rng(0)
    zero = pd.Series(rng.normal(0, 0.01, 1000) - 0.0)
    zero = zero - zero.mean()
    assert bootstrap_kelly(zero) <= 0  # AC-12.8.1
    good = pd.Series(rng.normal(0.0008, 0.01, 1500))
    base = bootstrap_kelly(good, disaster_p=0.0)
    assert base > 0
    for p_ in (0.001, 0.005, 0.02):  # AC-12.8.2
        assert bootstrap_kelly(good, disaster_p=p_) <= base


def test_sleeves_zero_budget_for_negative_kelly():
    rng = np.random.default_rng(1)
    R = pd.DataFrame({"good": rng.normal(0.002, 0.01, 1500), "also": rng.normal(0.0015, 0.008, 1500),
                      "bad": rng.normal(-0.0005, 0.01, 1500)})
    out = allocate_sleeves(R, appetite=None)
    assert out.loc["bad", "weight"] == 0 and out.loc["bad", "budget"] == 0
    assert abs(out["weight"].sum() - 1) < 1e-9 and (out.loc[["good", "also"], "weight"] > 0).all()
