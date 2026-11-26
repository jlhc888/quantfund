"""Fixed-width fractional differencing (SPEC-02 §02.6; ML4T ch9, Hands-On ch6).

Integer differencing (d=1) makes prices stationary but erases memory; fractional d in (0,1) keeps as much
memory as possible while passing a stationarity test. Choose d on the TRAINING window only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fracdiff_weights(d: float, thresh: float = 1e-4, max_len: int = 10_000) -> np.ndarray:
    w = [1.0]
    k = 1
    while k < max_len:
        wk = -w[-1] * (d - k + 1) / k
        if abs(wk) < thresh:
            break
        w.append(wk)
        k += 1
    return np.array(w)


def fracdiff(x: pd.Series, d: float, thresh: float = 1e-4) -> pd.Series:
    w = fracdiff_weights(d, thresh)
    width = len(w)
    vals = x.to_numpy(float)
    out = np.full(len(vals), np.nan)
    for t in range(width - 1, len(vals)):
        window = vals[t - width + 1 : t + 1][::-1]
        if np.isfinite(window).all():
            out[t] = float(np.dot(w, window))
    return pd.Series(out, index=x.index, name=x.name)


def min_d_stationary(x: pd.Series, grid: np.ndarray | None = None, pvalue: float = 0.05, thresh: float = 1e-3) -> float:
    from statsmodels.tsa.stattools import adfuller

    grid = np.round(np.arange(0, 1.0001, 0.05), 2) if grid is None else grid
    for d in grid:
        y = fracdiff(x, d, thresh).dropna()
        if len(y) > 50 and adfuller(y, maxlag=1, regression="c", autolag=None)[1] < pvalue:
            return float(d)
    return 1.0
