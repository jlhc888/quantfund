"""Implied volatility: bounds check -> Newton (Brenner-Subrahmanyam seed) -> Brent fallback (SPEC-07 §07.2)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from quantfund.options import bsm


def no_arb_bounds(S, K, T, r, q=0.0, kind="call") -> tuple[float, float]:
    fs, fk = S * np.exp(-q * T), K * np.exp(-r * T)
    if kind == "call":
        return max(fs - fk, 0.0), fs
    return max(fk - fs, 0.0), fk


def implied_vol(market_price, S, K, T, r, q=0.0, kind="call", tol=1e-10, max_iter=100,
                lo=1e-6, hi=5.0) -> float:
    lb, ub = no_arb_bounds(S, K, T, r, q, kind)
    if not (lb - 1e-12 <= market_price <= ub + 1e-12):
        return float("nan")
    sigma = max(np.sqrt(2 * np.pi / T) * market_price / S, 0.05)
    for _ in range(max_iter):
        diff = bsm.price(S, K, T, r, sigma, q, kind) - market_price
        if abs(diff) < tol:
            return float(sigma)
        v = bsm.vega(S, K, T, r, sigma, q)
        if v < 1e-8:
            break
        nxt = sigma - diff / v
        if not (lo < nxt < hi):
            break
        sigma = nxt
    f = lambda s: bsm.price(S, K, T, r, s, q, kind) - market_price
    try:
        return float(brentq(f, lo, hi, xtol=1e-12, maxiter=500))
    except ValueError:
        return float("nan")
