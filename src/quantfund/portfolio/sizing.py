"""Position sizing (SPEC-05 §05.3; Bernut ch6, ML4T ch17).

Universal formula: shares = (pct * NAV * signal) / unit_risk, always rounded toward zero.
Kelly is a *ceiling*: full Kelly on noisy estimates implies absurd leverage, use <= 1/2.
"""

from __future__ import annotations

import numpy as np


def floor_to_lot(shares, lot: int = 1):
    s = np.asarray(shares, float)
    return (np.trunc(s / lot) * lot).astype(int) if np.ndim(s) else int(np.trunc(float(s) / lot) * lot)


def target_shares(target_value, price, lot: int = 1):
    return floor_to_lot(np.asarray(target_value, float) / np.asarray(price, float), lot)


def risk_budget_shares(nav: float, risk_pct: float, stop_distance: float, lot: int = 1) -> int:
    """Shares such that hitting the stop loses risk_pct of NAV."""
    return floor_to_lot(nav * risk_pct / stop_distance, lot)


def vol_target_shares(nav: float, annual_vol_target: float, price: float, daily_vol: float,
                      n_positions: int = 1, lot: int = 1) -> int:
    """Bernut: daily target = annual / sqrt(252) / sqrt(N)."""
    daily_risk = annual_vol_target / np.sqrt(252) / np.sqrt(n_positions)
    return floor_to_lot(nav * daily_risk / (price * daily_vol), lot)


def kelly_fraction(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """f = W/|L| - (1-W)/G  for returns-based win/loss sizes (Bernut ch5)."""
    return win_rate / abs(avg_loss) - (1 - win_rate) / avg_win


def fractional_kelly(win_rate: float, avg_win: float, avg_loss: float, fraction: float = 0.5,
                     cap: float = 1.0) -> float:
    return float(np.clip(fraction * kelly_fraction(win_rate, avg_win, avg_loss), -cap, cap))


def continuous_kelly(mu: float, sigma: float) -> float:
    return mu / sigma**2
