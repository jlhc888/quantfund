"""Causal transforms (SPEC-02 §02.1). Every function uses only rows <= t (FEAT-CAUSAL)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(px: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    return np.log(px / px.shift(n))


def simple_returns(px: pd.DataFrame, n: int = 1) -> pd.DataFrame:
    return px / px.shift(n) - 1


def rolling_zscore(x: pd.DataFrame, window: int, min_periods: int | None = None) -> pd.DataFrame:
    mp = min_periods or window
    m = x.rolling(window, min_periods=mp).mean()
    s = x.rolling(window, min_periods=mp).std()
    return (x - m) / s.replace(0, np.nan)


def expanding_zscore(x: pd.DataFrame, min_periods: int = 63) -> pd.DataFrame:
    m = x.expanding(min_periods=min_periods).mean()
    s = x.expanding(min_periods=min_periods).std()
    return (x - m) / s.replace(0, np.nan)


def cs_rank(x: pd.DataFrame) -> pd.DataFrame:
    """Per-date percentile rank in (0, 1]."""
    return x.rank(axis=1, pct=True)


def cs_zscore(x: pd.DataFrame, clip: float | None = 3.0) -> pd.DataFrame:
    z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1).replace(0, np.nan), axis=0)
    return z.clip(-clip, clip) if clip else z


def winsorize_cs(x: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    lo = x.quantile(lower, axis=1)
    hi = x.quantile(upper, axis=1)
    return x.clip(lo, hi, axis=0)


def ewma_vol(r: pd.DataFrame, halflife: float = 20, annualize: int = 252) -> pd.DataFrame:
    return np.sqrt((r**2).ewm(halflife=halflife, min_periods=int(halflife)).mean() * annualize)


def demean_cs(x: pd.DataFrame) -> pd.DataFrame:
    return x.sub(x.mean(axis=1), axis=0)
