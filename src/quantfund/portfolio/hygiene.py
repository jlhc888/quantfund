"""Rebalance hygiene (SPEC-12 §12.7): no-trade band, lot-rounding sanity, hysteresis state machine.

First principle: a trade whose cost exceeds the alpha it captures is a pure loss. Skipping it costs a little
tracking error and saves certain cost. Likewise an overlay that flips on noise generates turnover with no edge.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def trade_band(cost: pd.Series | float, sigma: pd.Series, ic: float, k: float = 1.0, max_band: float = 0.05
               ) -> pd.Series:
    """band_i = k · cost_i / (σ_i · IC): the move in weight below which the expected alpha of trading
    (∝ IC·σ_i per unit of weight) does not pay for its cost. Capped at ``max_band``. IC ≤ 0 -> max band."""
    sigma = sigma.astype(float)
    c = cost if isinstance(cost, pd.Series) else pd.Series(cost, index=sigma.index)
    if ic <= 0:
        return pd.Series(max_band, index=sigma.index)
    band = k * c.reindex(sigma.index).fillna(c.mean() if len(c) else 0) / (sigma.clip(lower=1e-6) * ic)
    return band.clip(upper=max_band).fillna(max_band)


def apply_no_trade_band(target: pd.Series, current: pd.Series, band: pd.Series | float, nav: float | None = None,
                        min_trade_notional: float = 0.0) -> pd.Series:
    """Keep the current weight wherever |target − current| < band (or the trade is below min notional)."""
    idx = target.index.union(current.index)
    t, c = target.reindex(idx).fillna(0.0), current.reindex(idx).fillna(0.0)
    b = band.reindex(idx).fillna(0.0) if isinstance(band, pd.Series) else pd.Series(band, index=idx)
    skip = (t - c).abs() < b
    if nav is not None and min_trade_notional > 0:
        skip |= ((t - c).abs() * nav) < min_trade_notional
    return t.where(~skip, c)


def round_to_lots(w: pd.Series, nav: float, prices: pd.Series, lot: int = 1) -> tuple[pd.Series, bool]:
    """Round target weights to whole lots; returns (rounded weights, sanity) where sanity asserts
    |w_rounded − w| ≤ lot·price/NAV for every name."""
    px = prices.reindex(w.index)
    shares = np.trunc(w * nav / px / lot) * lot
    wr = shares * px / nav
    ok = bool(((wr - w).abs() <= lot * px / nav + 1e-12).all())
    return wr.fillna(0.0), ok


@dataclass
class Hysteresis:
    """Enter state S when x > θ_in for n consecutive observations; leave when x < θ_out for n (θ_out < θ_in).
    After any change the counter restarts, so the state can change at most once per n observations."""

    theta_in: float
    theta_out: float
    n: int = 3
    state: bool = False
    _count: int = field(default=0, repr=False)

    def __post_init__(self):
        if self.theta_out >= self.theta_in:
            raise ValueError("theta_out must be below theta_in")

    def update(self, x: float) -> bool:
        cond = (x > self.theta_in) if not self.state else (x < self.theta_out)
        self._count = self._count + 1 if cond else 0
        if self._count >= self.n:
            self.state = not self.state
            self._count = 0
        return self.state

    def run(self, xs) -> pd.Series:
        idx = xs.index if isinstance(xs, pd.Series) else range(len(xs))
        return pd.Series([self.update(float(x)) for x in xs], index=idx)
