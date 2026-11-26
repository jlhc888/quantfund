"""Shared wiring used by BOTH the backtest CLI and the live runner (principle P1: one code path)."""

from __future__ import annotations

import pandas as pd

from quantfund.backtest import BacktestConfig, run_backtest
from quantfund.core.config import FundConfig
from quantfund.costs import CostModel
from quantfund.data import Panel, SyntheticConfig, generate_panel
from quantfund.data.adapters import CSVAdapter, YFinanceAdapter
from quantfund.portfolio import Compose, ConstructionConfig, DrawdownLadder, RiskAppetite, VolTarget, scores_to_weights
from quantfund.signals import get_strategy


def load_panel(cfg: FundConfig) -> Panel:
    d = cfg.data
    if d.source == "synthetic":
        return generate_panel(SyntheticConfig(n_assets=d.synthetic_assets, start=d.start, end=d.end,
                                              seed=d.synthetic_seed, benchmark_symbol=d.benchmark))
    if d.source == "csv":
        return CSVAdapter(d.csv_dir).fetch(d.symbols, d.start, d.end)
    return YFinanceAdapter().fetch(d.symbols, d.start, d.end)


def cost_model(cfg: FundConfig) -> CostModel:
    c = cfg.costs
    return CostModel(c.commission_bps, c.half_spread_bps, c.impact_eta)


def construction(cfg: FundConfig) -> ConstructionConfig:
    return ConstructionConfig(**cfg.construction.model_dump())


def overlay(cfg: FundConfig):
    o = cfg.overlay
    parts = []
    if o.risk_appetite:
        parts.append(RiskAppetite(dd_tol=o.dd_tol, min_risk=o.min_risk, max_risk=o.max_risk, shape=o.shape))
    if o.vol_target:
        parts.append(VolTarget(target=o.vol_target))
    if o.drawdown_ladder:
        parts.append(DrawdownLadder())
    return Compose(tuple(parts)) if parts else None


def compute_scores(panel: Panel, cfg: FundConfig) -> pd.DataFrame:
    params = {"benchmark": cfg.data.benchmark, **cfg.params}
    return get_strategy(cfg.strategy)(panel, params)


def compute_targets(panel: Panel, cfg: FundConfig, scores: pd.DataFrame | None = None) -> pd.DataFrame:
    scores = compute_scores(panel, cfg) if scores is None else scores
    rets = panel.field("close", adjusted=True).pct_change()
    return scores_to_weights(scores, rets, construction(cfg))


def backtest(panel: Panel, cfg: FundConfig, targets: pd.DataFrame | None = None, cost_multiplier: float = 1.0,
             use_overlay: bool = True):
    targets = compute_targets(panel, cfg) if targets is None else targets
    bc = BacktestConfig(initial_capital=cfg.initial_capital, cost_model=cost_model(cfg).scaled(cost_multiplier))
    return run_backtest(panel, targets, bc, overlay=overlay(cfg) if use_overlay else None)
