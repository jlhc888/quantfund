"""SPEC-10 cross-sectional factor risk model, attribution and gate G2b."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantfund.core.calendar import business_sessions, close_time_utc
from quantfund.data import SyntheticConfig, generate_panel
from quantfund.data.panel import Panel
from quantfund.data.reference import ReferenceData
from quantfund.portfolio.construction import ConstructionConfig, scores_to_weights
from quantfund.research.attribution import attribute, g2b_report, neutralize, placebo
from quantfund.risk.covariance import ledoit_wolf, sample_cov
from quantfund.risk.factor_model import (
    FactorModel,
    FactorModelConfig,
    bias_statistic,
    cross_section_wls,
)


@pytest.fixture(scope="module")
def syn():
    p = generate_panel(SyntheticConfig(n_assets=60, start="2014-01-01", end="2019-12-31", sector_vol=0.15))
    fm = FactorModel(p, p.reference, p.secmaster, FactorModelConfig(min_sector_names=3)).fit()
    return p, fm


# ------------------------------------------------------------------ AC-10.1 / 10.2 planted factors
def _planted(T=250, N=300, S=5, K=4, seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    names = [f"N{i}" for i in range(N)]
    sectors = pd.Series(rng.integers(0, S, N), index=names).map(lambda s: f"SEC{s}")
    mcap = pd.Series(np.exp(rng.normal(22, 1.2, N)), index=names)
    capw = mcap / mcap.sum()
    labs = sorted(sectors.unique())
    cw = np.array([capw[sectors == s].sum() for s in labs])
    out = []
    for _ in range(T):
        X = pd.DataFrame(rng.normal(size=(N, K)), index=names, columns=[f"st{k}" for k in range(K)])
        fm_, fs, fst = rng.normal(0, 0.01), rng.normal(0, 0.006, S), rng.normal(0, 0.004, K)
        fs = fs - (cw @ fs) / cw.sum()  # truth satisfies the identification constraint
        D = (sectors.to_numpy()[:, None] == np.array(labs)[None, :]).astype(float)
        y = fm_ + D @ fs + X.to_numpy() @ fst + rng.normal(0, noise, N)
        out.append((pd.Series(y, index=names), X, np.r_[fm_, fs, fst]))
    return out, sectors, mcap, capw, labs


def test_ac_10_1_planted_factor_recovery_and_sum_to_zero():
    data, sectors, mcap, capw, labs = _planted()
    est, true = [], []
    for y, X, f in data:
        cs = cross_section_wls(y, X, sectors, np.sqrt(mcap), capw, huber_c=None)
        est.append(cs.f.to_numpy())
        true.append(f)
        sec_cw = np.array([capw[sectors == s].sum() for s in labs])
        assert abs(sec_cw @ cs.f[labs].to_numpy()) < 1e-10
    est, true = np.array(est), np.array(true)
    corr = [np.corrcoef(est[:, k], true[:, k])[0, 1] for k in range(est.shape[1])]
    assert min(corr) > 0.95, corr


def test_ac_10_2_residuals_wls_orthogonal_to_exposures():
    data, sectors, mcap, capw, labs = _planted(T=5)
    for y, X, _ in data:
        cs = cross_section_wls(y, X, sectors, np.sqrt(mcap), capw, huber_c=None)
        D = pd.get_dummies(sectors).astype(float)
        B = pd.concat([pd.Series(1.0, index=y.index, name="market"), D, X], axis=1)
        assert np.abs(B.to_numpy().T @ (np.sqrt(mcap).to_numpy() * cs.resid.to_numpy())).max() < 1e-8


def test_huber_fit_keeps_raw_residuals():
    data, sectors, mcap, capw, _ = _planted(T=1)
    y, X, _ = data[0]
    y = y.copy()
    y.iloc[0] = 0.8  # outlier
    cs = cross_section_wls(y, X, sectors, np.sqrt(mcap), capw, huber_c=1.345)
    clean = cross_section_wls(y.drop(y.index[0]), X.drop(y.index[0]), sectors.drop(y.index[0]),
                              np.sqrt(mcap.drop(y.index[0])), capw.drop(y.index[0]), huber_c=None)
    assert abs(cs.f["market"] - clean.f["market"]) < 2e-3  # the outlier barely moves the fit
    assert cs.resid.iloc[0] > 0.7  # but its residual is taken from the raw return


# ------------------------------------------------------------------ AC-10.3 / 10.4
def test_ac_10_3_cov_symmetric_pd(syn):
    p, fm = syn
    rm = fm.risk_model(p.dates[-1])
    S = rm.cov().to_numpy()
    assert np.allclose(S, S.T) and np.linalg.eigvalsh(S).min() > 0 and (rm.D > 0).all()
    d = rm.risk_decomp(pd.Series(1 / len(rm.B), index=rm.B.index))
    assert abs(d["total_var"] - d["factor_var"] - d["specific_var"]) < 1e-15 and 0 < d["factor_share"] < 1


def test_ac_10_4_exposures_are_causal(syn):
    p, fm = syn
    t = p.dates[900]
    sub = FactorModel(p.between(end=t), p.reference, p.secmaster, FactorModelConfig(min_sector_names=3))
    pd.testing.assert_frame_equal(sub.exposures(t), fm.exposures(t))


def test_risk_model_uses_only_known_factor_returns(syn):
    p, fm = syn
    t = p.dates[700]
    assert fm.usable_until(t) == p.dates[698]
    sub = FactorModel(p.between(end=t), p.reference, p.secmaster, FactorModelConfig(min_sector_names=3)).fit()
    a, b = fm.risk_model(t), sub.risk_model(t)
    np.testing.assert_allclose(a.F.to_numpy(), b.F.to_numpy(), atol=1e-14)
    np.testing.assert_allclose(a.D.to_numpy(), b.D.to_numpy(), atol=1e-14)


# ------------------------------------------------------------------ AC-10.5 bias statistic
def _random_book_z(p, fm, cfg_fm, horizon, n=100):
    y = fm.next_open_returns()
    rng = np.random.default_rng(0)
    W = [rng.normal(size=len(fm.universe)) for _ in range(n)]
    zs = [[] for _ in W]
    rd = p.dates[400::21]
    m = FactorModel(p, p.reference, p.secmaster, cfg_fm)
    m.f, m.eps, m.r2 = fm.f, fm.eps, fm.r2
    for i, t in enumerate(rd[:-1]):
        rm = m.risk_model(t)
        names = rm.B.index
        Y = y.loc[(y.index > t) & (y.index <= rd[i + 1]), names]
        Y = Y[Y.notna().all(axis=1)]
        k = len(Y) // horizon * horizon
        agg = Y.iloc[:k].groupby(np.arange(k) // horizon).sum()
        for j, wv in enumerate(W):
            w = pd.Series(wv[: len(names)], index=names)
            w /= w.abs().sum()
            zs[j] += list((agg @ w) / (rm.vol(w) * np.sqrt(horizon)))
    return np.median([np.std(z) for z in zs])


def test_ac_10_5_bias_statistic_calibrated(syn):
    """Daily bias with Newey-West off; 5-day bias with NW on. The synthetic generator's open-to-open returns are
    MA(1) by construction (each day's open shares the shock of the next close), which NW correctly adds to
    multi-day risk but which must not be charged to a one-day forecast."""
    p, fm = syn
    daily = _random_book_z(p, fm, FactorModelConfig(min_sector_names=3, nw_lags=0), 1)
    weekly = _random_book_z(p, fm, FactorModelConfig(min_sector_names=3, nw_lags=2), 5)
    assert 0.9 <= daily <= 1.1, daily
    assert 0.9 <= weekly <= 1.1, weekly
    z = pd.Series(np.random.default_rng(1).normal(0, 0.01, 600))
    assert abs(bias_statistic(z, pd.Series(0.01, index=z.index)).iloc[-1] - 1) < 0.15


# ------------------------------------------------------------------ AC-10.6 knockout
def _mv_long_short(cov: pd.DataFrame, cap: float = 0.1) -> np.ndarray:
    from scipy.optimize import minimize

    S = cov.to_numpy()
    S = S / np.mean(np.diag(S))  # daily variances (~1e-4) sit below SLSQP's tolerances unless rescaled
    n = len(S)
    return minimize(lambda w: w @ S @ w, np.full(n, 1 / n), jac=lambda w: 2 * S @ w, bounds=[(-cap, cap)] * n,
                    constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP",
                    options={"maxiter": 1000, "ftol": 1e-12}).x


def test_ac_10_6_factor_cov_beats_sample_cov_oos():
    """Min-variance (shorts allowed, |w| ≤ 10%) on 120 names, monthly, out of sample: factor covariance vs the
    126-day sample covariance (and Ledoit-Wolf). Default (equity) half-lives."""
    p = generate_panel(SyntheticConfig(n_assets=120, start="2014-01-01", end="2019-12-31", sector_vol=0.15))
    fm = FactorModel(p, p.reference, p.secmaster, FactorModelConfig(min_sector_names=5)).fit()
    y = fm.next_open_returns()
    r = p.field("close", adjusted=True).pct_change(fill_method=None)
    realised = {"factor": [], "sample": [], "lw": []}
    for t in p.dates[500:-21:21]:
        rm = fm.risk_model(t)
        names = [n for n in rm.B.index if r.loc[:t, n].iloc[-126:].notna().all()]
        nxt = y.loc[y.index > t].iloc[:21][names].fillna(0.0).to_numpy()
        win = r.loc[:t, names].iloc[-126:]
        for k, cov in (("factor", rm.cov(names)), ("sample", sample_cov(win)), ("lw", ledoit_wolf(win)[0])):
            realised[k] += list(nxt @ _mv_long_short(cov))
    v = {k: np.std(x) for k, x in realised.items()}
    assert v["factor"] < 0.8 * v["sample"] and v["factor"] < v["lw"], v


# ------------------------------------------------------------------ AC-10.7 gate G2b
def _toy_universe(seed=0, N=80, T=900, size_prem=0.0012, kappa=0.003, phi=0.9):
    """Returns with a planted size premium and planted idiosyncratic alpha (AR(1), known one day ahead)."""
    rng = np.random.default_rng(seed)
    dates = business_sessions("2015-01-01", "2020-12-31")[:T]
    names = [f"T{i:02d}" for i in range(N)]
    shares = np.exp(rng.normal(18, 1.5, N))
    size_z = (np.log(shares) - np.log(shares).mean()) / np.log(shares).std()
    a = rng.normal(size=N)
    A = np.empty((T, N))
    r = np.empty((T, N))
    for t in range(T):
        A[t] = a
        f_m, f_s = rng.normal(0.0003, 0.009), rng.normal(size_prem, 0.004)
        r[t] = f_m + size_z * f_s + rng.normal(0, 0.015, N)
        if t > 0:
            r[t] += kappa * A[t - 1]
        a = phi * a + np.sqrt(1 - phi**2) * rng.normal(size=N)
    px = 50 * np.exp(np.cumsum(r, axis=0))
    close = pd.DataFrame(px, index=dates, columns=names)
    opn = close.shift(1).fillna(close.iloc[0])
    fields = {"open": opn, "high": np.maximum(opn, close) * 1.001, "low": np.minimum(opn, close) * 0.999,
              "close": close, "volume": pd.DataFrame(1e6, index=dates, columns=names)}
    avail = pd.DataFrame({n: [close_time_utc(d) for d in dates] for n in names}, index=dates)
    panel = Panel.from_wide(fields, available_at=avail)
    ref = ReferenceData(pd.DataFrame(
        [(n, "shares_out", float(shares[i]), dates[0], None, close_time_utc(dates[0])) for i, n in enumerate(names)] +
        [(n, "sector", f"SEC{i % 4}", dates[0], None, close_time_utc(dates[0])) for i, n in enumerate(names)],
        columns=["entity", "field", "value", "valid_from", "valid_to", "available_at"]))
    alpha = pd.DataFrame(A, index=dates, columns=names)  # A[t] drives r[t+1]: known at the close of t
    return panel, ref, alpha


def test_ac_10_7_g2b_size_strategy_fails_alpha_strategy_passes():
    panel, ref, alpha = _toy_universe()
    fm = FactorModel(panel, ref, None, FactorModelConfig(min_sector_names=10, min_history=40)).fit()
    rets = panel.field("close", adjusted=True).pct_change(fill_method=None)
    cc = ConstructionConfig(mode="long_short_quantile", quantile=0.2, allocator="equal_weight", rebalance="weekly",
                            max_weight=0.2)
    size_scores = np.log(panel.field("close") * float(1)).mul(0).add(
        pd.Series({n: np.log(ref.df.query("field=='shares_out' and entity==@n")["value"].iloc[0]) for n in
                   panel.symbols}), axis=1)
    start = panel.dates[300]
    size_scores, alpha_scores = size_scores.loc[start:], alpha.loc[start:]
    rep_size = g2b_report(size_scores, scores_to_weights(size_scores, rets, cc), fm, n_placebo=100)
    # the alpha book is built factor-neutral (score-weighted on neutralised scores), as G2b's exposure bounds
    # presuppose in-solver factor bands (SPEC-12 §12.4); a small raw quantile book fails them on noise alone
    neutral = neutralize(alpha_scores, fm, ["sector", *fm.styles_])
    sw = ConstructionConfig(mode="score_weighted", rebalance="weekly", max_weight=1.0)
    rep_alpha = g2b_report(alpha_scores, scores_to_weights(neutral, rets, sw), fm, n_placebo=100)
    assert rep_size["raw_ic_t"] > 2 and abs(rep_size["residual_ic"]) < 0.02 and not rep_size["passed"]
    assert not rep_size["checks"]["residual_ic"]
    assert rep_alpha["passed"], rep_alpha["checks"]
    # placebo reproducible from its seed
    w = scores_to_weights(alpha_scores, rets, cc)
    rd = w.dropna(how="all").index
    a = placebo(fm.next_open_returns(), 16, rd, 20, seed=7)
    b = placebo(fm.next_open_returns(), 16, rd, 20, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_neutralize_removes_exposure(syn):
    p, fm = syn
    t = p.dates[800]
    B = fm.exposures(t)
    scores = pd.DataFrame([B["size"] * 2 + 0.1 * np.random.default_rng(0).normal(size=len(B))], index=[t])
    res = neutralize(scores, fm, ["size"]).loc[t].dropna()
    assert abs(np.corrcoef(res, B.loc[res.index, "size"])[0, 1]) < 1e-8


def test_attribute_recovers_beta_and_alpha():
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.normal(0, 0.01, (1500, 2)), columns=["a", "b"])
    r = 0.0004 + 0.7 * f["a"] - 0.3 * f["b"] + rng.normal(0, 0.002, 1500)
    res = attribute(r, f)
    assert abs(res.betas["a"] - 0.7) < 0.02 and abs(res.alpha_ann - 0.1) < 0.03 and res.alpha_t > 2
