"""Model-free implied variance, CBOE (VIX) method (SPEC-14 §14.4).

σ² = (2/T) Σ (ΔK_i / K_i²) e^{rT} Q(K_i) − (1/T)(F/K₀ − 1)²

1. F from parity at the strike with minimum |C − P|: F = K* + e^{rT}(C − P).
2. K₀ = the first strike at or below F.
3. OTM strip: puts below K₀, calls above, the average of both at K₀; moving away from K₀, stop after two
   consecutive zero bids.
4. ΔK_i = (K_{i+1} − K_{i−1})/2 (one-sided at the ends).
5. Interpolate the two maturities bracketing 30 days in total variance (VIX: "constant 30-day maturity").
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _mid(b, a):
    return (b + a) / 2


def model_free_variance(chain: pd.DataFrame, T: float, DF: float) -> dict:
    """chain columns: strike, call_bid, call_ask, put_bid, put_ask (sorted or not)."""
    c = chain.sort_values("strike").reset_index(drop=True)
    cm, pm = _mid(c["call_bid"], c["call_ask"]), _mid(c["put_bid"], c["put_ask"])
    i = int(np.argmin((cm - pm).abs().to_numpy()))
    F = float(c["strike"].iloc[i] + (cm.iloc[i] - pm.iloc[i]) / DF)
    below = c.index[c["strike"] <= F]
    k0 = int(below[-1]) if len(below) else 0
    K0 = float(c["strike"].iloc[k0])
    use: dict[int, float] = {k0: (cm.iloc[k0] + pm.iloc[k0]) / 2}
    zeros = 0
    for j in range(k0 - 1, -1, -1):  # puts, moving down
        if c["put_bid"].iloc[j] <= 0:
            zeros += 1
            if zeros >= 2:
                break
            continue
        zeros = 0
        use[j] = float(pm.iloc[j])
    zeros = 0
    for j in range(k0 + 1, len(c)):  # calls, moving up
        if c["call_bid"].iloc[j] <= 0:
            zeros += 1
            if zeros >= 2:
                break
            continue
        zeros = 0
        use[j] = float(cm.iloc[j])
    idx = sorted(use)
    K = c["strike"].to_numpy()[idx]
    Q = np.array([use[j] for j in idx])
    dK = np.empty_like(K)
    dK[1:-1] = (K[2:] - K[:-2]) / 2
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]
    var = 2 / T * np.sum(dK / K**2 * Q / DF) - (F / K0 - 1) ** 2 / T
    return {"variance": float(var), "vol": float(np.sqrt(max(var, 0.0))), "F": F, "K0": K0, "n_strikes": len(K)}


def interpolate_30d(T1: float, var1: float, T2: float, var2: float, target: float = 30 / 365) -> float:
    """Constant-maturity variance from the two maturities bracketing the target (linear in total variance)."""
    w1, w2 = var1 * T1, var2 * T2
    w = w1 + (w2 - w1) * (target - T1) / (T2 - T1)
    return float(w / target)
