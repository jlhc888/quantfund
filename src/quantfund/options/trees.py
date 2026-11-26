"""Cox-Ross-Rubinstein binomial tree, European & American (SPEC-07 §07.3; Options ch5).

Default: one step per trading day (252*T, min 50). American exercise = max(intrinsic, continuation).
"""

from __future__ import annotations

import numpy as np


def crr_price(S, K, T, r, sigma, q=0.0, kind="call", american=False, steps: int | None = None) -> float:
    n = steps or max(int(round(252 * T)), 50)
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("risk-neutral probability outside (0,1); increase steps")
    disc = np.exp(-r * dt)
    j = np.arange(n + 1)
    ST = S * u**j * d ** (n - j)
    payoff = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    V = payoff
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if american:
            Si = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            intrinsic = np.maximum(Si - K, 0) if kind == "call" else np.maximum(K - Si, 0)
            V = np.maximum(V, intrinsic)
    return float(V[0])
