"""Backtest ⇄ live parity still holds with the SPEC-10/12 construction features switched on: factor covariance
(risk model refitted inside the live runner from its as-of view, reference data carried point-in-time) and the
no-trade band (live seeds it from the previous construction target journaled in decision_computed)."""

from __future__ import annotations

from quantfund.core.config import FundConfig
from quantfund.data import SyntheticConfig, generate_panel
from quantfund.live.replay import backtest_for_replay, parity_report, replay_live
from quantfund.risk.limits import RiskLimits


def test_parity_with_factor_cov_and_no_trade_band(tmp_path):
    p = generate_panel(SyntheticConfig(n_assets=14, start="2015-01-01", end="2019-12-31", seed=5, n_delist=0,
                                       n_late_listing=0, split_prob=0.002, sector_vol=0.1))
    cfg = FundConfig(construction={"rebalance": "monthly", "max_weight": 0.2, "quantile": 0.3,
                                   "allocator": "min_variance", "cov_estimator": "factor", "no_trade_band": 0.01},
                     limits=RiskLimits(max_weight=0.3, max_gross=1.6, net_min=-0.3, net_max=0.3,
                                       max_order_notional_pct=0.5))
    start, end = p.dates[-130], p.dates[-1]
    rp = replay_live(cfg, p, start, end, state_dir=str(tmp_path / "replay"))
    bt, targets = backtest_for_replay(cfg, p, start, end)
    rep = parity_report(rp, bt, targets, start)
    assert rep["n_decisions"] >= 5
    assert rep["max_target_diff"] < 1e-9, rep
    assert abs(rep["cum_diff_bps"]) < 1e-6, rep
