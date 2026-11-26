"""Stress testing (SPEC-05 §05.9; ML4T ch19)."""

from __future__ import annotations

import pandas as pd

from quantfund.costs.models import CostModel

MARKET_SHOCKS = {"mkt_-10%": -0.10, "mkt_-20%": -0.20, "mkt_-35%": -0.35, "mkt_+10%": 0.10}

# (vol multiplier, spread multiplier, impact multiplier, correlation add-on)
COST_STRESS = {
    "base": (1.0, 1.0, 1.0, 0.0),
    "moderate": (1.5, 2.0, 1.5, 0.2),
    "severe": (2.0, 3.0, 2.0, 0.3),
    "crisis": (3.0, 5.0, 3.0, 0.7),
    "liquidity_crisis": (1.5, 10.0, 5.0, 0.2),
}


def scenario_pnl(weights: pd.Series, betas: pd.Series, shocks: dict[str, float] = MARKET_SHOCKS) -> pd.Series:
    """First-order P&L (fraction of NAV) of beta exposure under market shocks."""
    net_beta = float((weights * betas.reindex(weights.index).fillna(1.0)).sum())
    return pd.Series({k: net_beta * v for k, v in shocks.items()}, name="pnl")


def stressed_cost_model(base: CostModel, scenario: str) -> CostModel:
    vol_m, spread_m, impact_m, _ = COST_STRESS[scenario]
    return CostModel(
        commission_bps=base.commission_bps,
        half_spread_bps=base.half_spread_bps * spread_m,
        impact_eta=base.impact_eta * impact_m * vol_m,
        min_commission=base.min_commission,
        multiplier=base.multiplier,
    )


def historical_replay(weights: pd.Series, returns: pd.DataFrame, windows: dict[str, tuple[str, str]]) -> pd.Series:
    out = {}
    for name, (a, b) in windows.items():
        sub = returns.loc[a:b, weights.index.intersection(returns.columns)]
        if len(sub):
            daily = (sub.fillna(0) * weights.reindex(sub.columns)).sum(axis=1)
            out[name] = float((1 + daily).prod() - 1)
    return pd.Series(out, name="replay_return")
