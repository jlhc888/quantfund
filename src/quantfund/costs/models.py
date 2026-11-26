"""Transaction-cost models in bps of notional, one-way (SPEC-05 §05.11; ML4T ch18).

cost_bps = commission + half_spread + eta * sigma_daily * sqrt(Q / ADV) * 1e4

The square-root law: impact grows with the square root of participation. Use the *upper* half of the
eta range in backtests (ML4T ch18: large-cap 0.1-0.3, mid 0.2-0.4, small 0.3-0.6).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class CostModel:
    commission_bps: float = 1.0
    half_spread_bps: float = 2.0
    impact_eta: float = 0.2
    min_commission: float = 0.0
    multiplier: float = 1.0  # sensitivity grid / stress scenarios

    def cost_bps(self, notional, adv_notional, sigma_daily):
        q = np.abs(np.asarray(notional, float))
        adv = np.maximum(np.asarray(adv_notional, float), 1.0)
        sig = np.nan_to_num(np.asarray(sigma_daily, float), nan=0.02)
        impact = self.impact_eta * sig * np.sqrt(q / adv) * 1e4
        return self.multiplier * (self.commission_bps + self.half_spread_bps + impact)

    def cost(self, notional, adv_notional, sigma_daily):
        q = np.abs(np.asarray(notional, float))
        c = q * self.cost_bps(q, adv_notional, sigma_daily) / 1e4
        return np.where(q > 0, np.maximum(c, self.min_commission), 0.0)

    def scaled(self, k: float) -> CostModel:
        return replace(self, multiplier=self.multiplier * k)


ZERO_COST = CostModel(0.0, 0.0, 0.0)


def capacity(participation_max: float, adv_notional: float, daily_turnover: float) -> float:
    """AUM at which daily trading hits the participation cap: rho * ADV / tau."""
    return participation_max * adv_notional / max(daily_turnover, 1e-12)


def break_even_cost(gross_returns, turnover) -> float:
    """Cost per $ traded (one-way) that would wipe out the gross edge: E[gross]/E[turnover]."""
    g, t = np.nanmean(gross_returns), np.nanmean(turnover)
    return float(g / t) if t > 0 else np.inf
