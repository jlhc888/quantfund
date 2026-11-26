"""SPEC-05 acceptance tests."""

import numpy as np
import pandas as pd
import pytest

from quantfund.costs import CostModel, break_even_cost, capacity
from quantfund.portfolio import ALLOCATORS, ConstructionConfig, RiskAppetite, VolTarget, scores_to_weights
from quantfund.portfolio.allocators import risk_contributions
from quantfund.portfolio.constraints import apply_constraints, check_constraints
from quantfund.portfolio.sizing import floor_to_lot, fractional_kelly, kelly_fraction, risk_budget_shares, target_shares
from quantfund.risk import covariance, drift, exposure, measures
from quantfund.risk.killswitch import KillLevel, KillSwitch
from quantfund.risk.limits import LadderAction, drawdown_ladder
from quantfund.risk.stress import scenario_pnl


def _cov(n=8, seed=0):
    rng = np.random.default_rng(seed)
    r = pd.DataFrame(rng.standard_normal((300, n)) * rng.uniform(0.005, 0.03, n), columns=[f"A{i}" for i in range(n)])
    r += 0.5 * r.mean(axis=1).to_numpy()[:, None]
    return r, covariance.ledoit_wolf(r)[0]


def test_ac_05_1_1_psd_and_shrinkage():
    r, _ = _cov()
    for m in (covariance.sample_cov(r), covariance.ewma_cov(r), covariance.ledoit_wolf(r)[0]):
        assert np.allclose(m, m.T) and np.linalg.eigvalsh(m).min() > 0
    assert 0 <= covariance.ledoit_wolf(r)[1] <= 1


@pytest.mark.parametrize("name", sorted(ALLOCATORS))
def test_ac_05_2_1_allocators_valid(name):
    _, cov = _cov()
    w = ALLOCATORS[name](cov)
    assert np.isfinite(w).all() and (w >= -1e-12).all() and w.sum() == pytest.approx(1.0)


def test_ac_05_2_2_erc_equal_contributions():
    _, cov = _cov()
    w = ALLOCATORS["risk_parity"](cov)
    rc = risk_contributions(w, cov)
    assert (rc / rc.sum()).std() < 1e-4


def test_ac_05_2_3_diagonal_identities():
    sd = np.array([0.1, 0.2, 0.3, 0.4])
    cov = pd.DataFrame(np.diag(sd**2), index=list("abcd"), columns=list("abcd"))
    iv = (1 / sd) / (1 / sd).sum()
    ivar = (1 / sd**2) / (1 / sd**2).sum()
    assert np.allclose(ALLOCATORS["risk_parity"](cov), iv, atol=1e-6)
    assert np.allclose(ALLOCATORS["inverse_vol"](cov), iv)
    assert np.allclose(ALLOCATORS["hrp"](cov), ivar, atol=1e-9)


def test_ac_05_3_1_sizing_rounds_toward_zero():
    assert floor_to_lot(199.9, 100) == 100 and floor_to_lot(-199.9, 100) == -100
    assert (np.abs(target_shares([10_000, -10_000], [33.0, 33.0])) * 33 <= 10_000).all()
    assert risk_budget_shares(1_000_000, 0.02, 1.0) == 20_000  # Bernut ch6 worked example
    assert kelly_fraction(0.6, 0.1, -0.1) == pytest.approx(2.0)
    assert fractional_kelly(0.6, 0.1, -0.1, 0.5, cap=0.5) == 0.5


def test_ac_05_4_1_risk_appetite_bounds_and_monotone():
    ra = RiskAppetite(dd_tol=-0.2, min_risk=0.2, max_risk=1.0, span=1, shape="linear")
    idx = pd.bdate_range("2020-01-01", periods=5)
    assert ra(pd.Series([1, 1.1, 1.2, 1.3, 1.4], idx)) == pytest.approx(1.0)
    assert ra(pd.Series([1, 1, 1, 0.7, 0.7], idx)) == pytest.approx(0.2)
    vals = [ra(pd.Series([1, 1, 1, 1, 1 - d], idx)) for d in (0.0, 0.05, 0.1, 0.15, 0.2)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    cons = RiskAppetite(dd_tol=-0.2, min_risk=0.2, max_risk=1.0, span=1, shape="conservative")
    aggr = RiskAppetite(dd_tol=-0.2, min_risk=0.2, max_risk=1.0, span=1, shape="aggressive")
    half = pd.Series([1, 1, 1, 1, 0.9], idx)
    assert cons(half) < ra(half) < aggr(half)


def test_vol_target_scales_inverse_to_vol():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(0)
    lo = pd.Series(np.cumprod(1 + 0.005 * rng.standard_normal(200)), idx)
    hi = pd.Series(np.cumprod(1 + 0.02 * rng.standard_normal(200)), idx)
    vt = VolTarget(target=0.10, max_leverage=3)
    assert vt(lo) > vt(hi)


def test_ac_05_5_1_constraints_always_satisfied():
    rng = np.random.default_rng(1)
    for _ in range(200):
        w = pd.Series(rng.standard_normal(15) * rng.uniform(0.01, 0.5))
        out, _ = apply_constraints(w, max_weight=0.1, max_gross=1.0, net_min=-0.1, net_max=0.1)
        assert check_constraints(out, 0.1, 1.0, -0.1, 0.1)


def test_construction_long_short_dollar_neutral(panel):
    from quantfund.signals import get_strategy

    s = get_strategy("momentum_12_1")(panel, {})
    r = panel.field("close", adjusted=True).pct_change()
    w = scores_to_weights(s, r, ConstructionConfig(allocator="inverse_vol", max_weight=0.2))
    live = w.dropna(how="all")
    live = live[live.abs().sum(axis=1) > 0]
    assert len(live) > 10
    assert np.allclose(live.sum(axis=1), 0, atol=1e-6)
    assert (live.abs().sum(axis=1) <= 1.0 + 1e-6).all()
    # rebalance only at month ends
    month_ends = set(pd.Series(panel.dates, index=panel.dates).groupby(panel.dates.to_period("M")).max())
    assert set(live.index) <= month_ends  # decisions only on the last session of each month


def test_ac_05_6_1_cvar_ge_var_and_drawdowns():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.standard_t(4, 2000) * 0.01, index=pd.bdate_range("2015-01-01", periods=2000))
    assert measures.historical_cvar(r) >= measures.historical_var(r)
    assert measures.max_drawdown(r) < 0
    tbl = measures.drawdown_table(r, 3)
    assert len(tbl) == 3 and tbl["depth"].iloc[0] == pytest.approx(measures.max_drawdown(r))
    k = measures.kupiec_pof(int((r < -measures.historical_var(r)).sum()), len(r))
    assert k["p_value"] > 0.05


def test_exposures():
    w = pd.Series({"a": 0.3, "b": 0.2, "c": -0.25, "d": -0.25})
    e = exposure.exposures(w, betas=pd.Series({"a": 1.5, "b": 1.0, "c": 0.5, "d": 0.5}))
    assert e["gross"] == pytest.approx(1.0) and e["net"] == pytest.approx(0.0)
    assert e["net_beta"] == pytest.approx(0.45 + 0.2 - 0.25)
    assert e["n_long"] == 2 and e["largest_smallest_ratio"] == pytest.approx(1.5)
    assert scenario_pnl(w, pd.Series({"a": 1.5, "b": 1.0, "c": 0.5, "d": 0.5}))["mkt_-20%"] == pytest.approx(-0.08)


def test_ac_05_8_1_killswitch_latched(tmp_path):
    p = tmp_path / "ks.json"
    KillSwitch(p).trip(KillLevel.FLATTEN, "test")
    ks = KillSwitch(p)
    assert ks.tripped and ks.level == KillLevel.FLATTEN
    ks.trip(KillLevel.PAUSE_SIGNALS, "lower")  # never downgrades
    assert KillSwitch(p).level == KillLevel.FLATTEN
    with pytest.raises(ValueError):
        ks.reset("", "")
    ks.reset("jon", "resolved")
    assert not KillSwitch(p).tripped
    assert len(ks.audit_path.read_text().splitlines()) == 3


def test_ac_05_8_2_ladder():
    assert drawdown_ladder(-0.01) == LadderAction.NORMAL
    assert drawdown_ladder(-0.06) == LadderAction.WATCH
    assert drawdown_ladder(-0.11) == LadderAction.REDUCE
    assert drawdown_ladder(-0.16) == LadderAction.NO_NEW_RISK
    assert drawdown_ladder(-0.25) == LadderAction.HALT


def test_ac_05_10_1_psi():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(5000)
    assert drift.psi(a, rng.standard_normal(5000)) < 0.02
    assert drift.psi(a, rng.standard_normal(5000) + 1.0) > 0.25


def test_ac_05_11_1_cost_monotone_concave():
    cm = CostModel(commission_bps=1, half_spread_bps=2, impact_eta=0.2)
    q = np.array([1e4, 1e5, 1e6, 4e6])
    c = cm.cost(q, 5e7, 0.02)
    assert np.all(np.diff(c) > 0)
    impact = cm.cost_bps(q, 5e7, 0.02) - 3
    assert impact[3] == pytest.approx(2 * impact[2])  # sqrt law: 4x size -> 2x impact bps
    assert cm.scaled(2).cost(1e6, 5e7, 0.02) == pytest.approx(2 * cm.cost(1e6, 5e7, 0.02))
    assert capacity(0.05, 1e9, 1.0) == pytest.approx(5e7)
    assert break_even_cost([0.0004] * 10, [0.04] * 10) == pytest.approx(0.01)
