"""Risk limits and the drawdown ladder (SPEC-05 §05.8; ML4T ch19, ch26). Hard limits live outside models."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class RiskLimits(BaseModel):
    max_weight: float = Field(0.10, gt=0)
    max_gross: float = Field(1.5, gt=0)
    net_min: float = -0.10
    net_max: float = 1.0
    max_sector_net: float = 0.35
    max_order_notional_pct: float = 0.10
    daily_loss_halt: float = -0.03
    max_drawdown_halt: float = -0.20
    max_turnover_per_rebalance: float = 1.0
    max_price_age_days: int = 1
    restricted: list[str] = []


class LadderAction(str, Enum):
    NORMAL = "NORMAL"
    WATCH = "WATCH"
    REDUCE = "REDUCE"
    NO_NEW_RISK = "NO_NEW_RISK"
    HALT = "HALT"


DEFAULT_LADDER = ((-0.20, LadderAction.HALT), (-0.15, LadderAction.NO_NEW_RISK),
                  (-0.10, LadderAction.REDUCE), (-0.05, LadderAction.WATCH))


def drawdown_ladder(dd: float, ladder=DEFAULT_LADDER) -> LadderAction:
    for threshold, action in ladder:
        if dd <= threshold:
            return action
    return LadderAction.NORMAL


LADDER_GROSS_MULT = {LadderAction.NORMAL: 1.0, LadderAction.WATCH: 1.0, LadderAction.REDUCE: 0.5,
                     LadderAction.NO_NEW_RISK: 0.5, LadderAction.HALT: 0.0}
