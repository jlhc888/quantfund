"""Range-based volatility estimators (SPEC-02 §02.2; ML4T ch8, Cookbook ch7).

Efficiency vs close-to-close: Parkinson ~5x, Garman-Klass ~7x, Yang-Zhang ~8-14x when gaps matter.
All annualised with 252 sessions. Inputs are *adjusted* OHLC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

A = 252


def close_to_close(close: pd.DataFrame, n: int = 21) -> pd.DataFrame:
    r = np.log(close / close.shift(1))
    return r.rolling(n).std() * np.sqrt(A)


def parkinson(high: pd.DataFrame, low: pd.DataFrame, n: int = 21) -> pd.DataFrame:
    x = np.log(high / low) ** 2
    return np.sqrt(x.rolling(n).mean() / (4 * np.log(2)) * A)


def garman_klass(open_, high, low, close, n: int = 21) -> pd.DataFrame:
    x = 0.5 * np.log(high / low) ** 2 - (2 * np.log(2) - 1) * np.log(close / open_) ** 2
    return np.sqrt(x.rolling(n).mean().clip(lower=0) * A)


def yang_zhang(open_, high, low, close, n: int = 21) -> pd.DataFrame:
    o = np.log(open_ / close.shift(1))  # overnight
    c = np.log(close / open_)  # open-to-close
    rs = np.log(high / close) * np.log(high / open_) + np.log(low / close) * np.log(low / open_)
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    var = o.rolling(n).var() + k * c.rolling(n).var() + (1 - k) * rs.rolling(n).mean()
    return np.sqrt(var.clip(lower=0) * A)


def true_range(high, low, close) -> pd.DataFrame:
    pc = close.shift(1)
    return np.maximum(high, pc.fillna(high)) - np.minimum(low, pc.fillna(low))


def atr(high, low, close, n: int = 14) -> pd.DataFrame:
    """Average true range (simple mean, Bernut ch6), in price units."""
    return true_range(high, low, close).rolling(n).mean()
