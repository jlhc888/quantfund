"""Backtest ⇄ live parity replay (SPEC-08 §08.7; qlib OnlineManager.simulate, ml4t-live parity contract).

ADR-3 promises that research and production share one code path. That promise only matters if it is TESTED:
replay the real ``run_daily`` over history against a ``ShadowBroker`` (fills at the next open with the backtest's
cost model and participation cap, OPG expiry, splits applied by the venue) and diff it against ``run_backtest``.
Divergences — NaN handling, rounding, overlay inputs, as-of filtering, sizing price — are the classic source of
"it worked in the backtest".
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantfund.backtest import BacktestConfig, BacktestResult, run_backtest
from quantfund.core.config import FundConfig
from quantfund.data.panel import Panel
from quantfund.execution.broker import ShadowBroker
from quantfund.live.runner import run_daily
from quantfund.pipeline import compute_targets, cost_model, overlay


@dataclass
class ReplayResult:
    equity: pd.Series
    targets: dict[pd.Timestamp, pd.Series] = field(default_factory=dict)
    orders: dict[pd.Timestamp, dict[str, int]] = field(default_factory=dict)
    statuses: dict[pd.Timestamp, str] = field(default_factory=dict)


def liquidity_inputs(panel: Panel, window: int = 21):
    c, v, adj = panel.field("close"), panel.field("volume"), panel.field("adj_factor")
    adjc = c * adj
    sigma = np.log(adjc / adjc.shift(1)).rolling(window, min_periods=5).std()
    adv_usd = (c * v).rolling(window, min_periods=5).mean()
    adv_sh = v.rolling(window, min_periods=1).mean()
    return adv_usd, adv_sh, sigma


def parity_backtest_config(cfg: FundConfig) -> BacktestConfig:
    """The backtest semantics the live path actually has (MOO orders sized at the decision close, OPG expiry =
    'drop' residuals, venue participation cap, live minimum trade size, no borrow/cash interest at the venue)."""
    return BacktestConfig(initial_capital=cfg.initial_capital, cost_model=cost_model(cfg), sizing="decision_close",
                          max_participation=cfg.execution.max_participation, residual_policy="drop",
                          min_trade_notional=cfg.execution.min_trade_notional, borrow_bps_annual=0.0,
                          cash_rate=0.0, max_margin=10.0)


def replay_live(cfg: FundConfig, panel: Panel, start, end, state_dir: str | None = None) -> ReplayResult:
    state_dir = state_dir or tempfile.mkdtemp(prefix="qf-replay-")
    cfg = cfg.model_copy(update={"state_dir": state_dir})
    dates = panel.dates[(panel.dates >= pd.Timestamp(start)) & (panel.dates <= pd.Timestamp(end))]
    broker = ShadowBroker(cfg.initial_capital, cost_model(cfg))
    opens, closes, adj = panel.field("open"), panel.field("close"), panel.field("adj_factor")
    adv_usd, adv_sh, sigma = liquidity_inputs(panel)
    out = ReplayResult(equity=pd.Series(dtype=float))
    prev = None
    for d in dates:
        if prev is not None:
            ratios = (adj.loc[d] / adj.loc[prev]).dropna()
            broker.apply_corporate_actions(ratios[ratios != 1].to_dict())
            if broker.open_orders():
                broker.settle(opens.loc[d].dropna().to_dict(), ts=f"{d.date()}T14:30:00+00:00",
                              adv_shares=adv_sh.loc[prev].to_dict(), max_participation=cfg.execution.max_participation,
                              adv_notional=adv_usd.loc[prev].to_dict(), sigma=sigma.loc[prev].to_dict())
        res = run_daily(cfg, panel, broker, d, printer=lambda *_: None)
        out.statuses[d] = res.status
        if res.detail.get("targets") is not None and res.status in ("traded", "trade", "flatten"):
            out.targets[d] = pd.Series(res.detail["targets"], dtype=float)
            out.orders[d] = {o["symbol"]: o["qty"] for o in res.detail.get("orders", [])}
        broker.set_prices(closes.loc[d].dropna().to_dict())
        out.equity.loc[d] = broker.nav()
        prev = d
    return out


def backtest_for_replay(cfg: FundConfig, panel: Panel, start, end) -> tuple[BacktestResult, pd.DataFrame]:
    """Same strategy, same window, same semantics — trading starts on the replay's first decision date."""
    view = panel.between(end=end)
    targets = compute_targets(view, cfg)
    targets.loc[targets.index < pd.Timestamp(start)] = np.nan
    return run_backtest(view, targets, parity_backtest_config(cfg), overlay=overlay(cfg)), targets


def parity_report(replay: ReplayResult, bt: BacktestResult, targets: pd.DataFrame, start) -> dict:
    eq_bt = bt.equity.loc[pd.Timestamp(start):]
    eq_lv = replay.equity.reindex(eq_bt.index)
    r_bt, r_lv = eq_bt.pct_change().dropna(), eq_lv.pct_change().dropna()
    corr = float(np.corrcoef(r_bt, r_lv)[0, 1]) if r_bt.std() > 0 and r_lv.std() > 0 else float("nan")
    cum_bps = float((eq_lv.iloc[-1] / eq_lv.iloc[0] - eq_bt.iloc[-1] / eq_bt.iloc[0]) * 1e4)
    max_dw = 0.0  # live (post-overlay, rounded) targets vs backtest targets × the backtest's own multiplier
    for d, live_t in replay.targets.items():
        if d in bt.gross_multiplier.index and d in targets.index:
            row = (targets.loc[d].fillna(0.0) * bt.gross_multiplier.loc[d]).round(6)
            row = row[row != 0]
            idx = live_t.index.union(row.index)
            max_dw = max(max_dw, float((live_t.reindex(idx).fillna(0) - row.reindex(idx).fillna(0)).abs().max()))
    return {"daily_return_corr": corr, "cum_diff_bps": cum_bps, "max_target_diff": max_dw,
            "n_sessions": len(eq_bt), "n_decisions": len(replay.targets),
            "n_bt_trades": int((bt.trades["kind"] == "rebalance").sum()),
            "final_equity_live": float(eq_lv.iloc[-1]), "final_equity_bt": float(eq_bt.iloc[-1])}
