"""Momentum & reversal features (SPEC-02 §02.3; Cookbook ch7, ML4T ch8)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(px: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """12-1 momentum: return from t-lookback to t-skip (skips the short-term reversal month)."""
    return px.shift(skip) / px.shift(lookback) - 1


def vol_scaled_momentum(px: pd.DataFrame, lookback: int = 252, skip: int = 21, vol_window: int = 126) -> pd.DataFrame:
    r = np.log(px / px.shift(1))
    vol = r.rolling(vol_window, min_periods=vol_window // 2).std()
    return np.log(px.shift(skip) / px.shift(lookback)) / (vol * np.sqrt(lookback - skip))


def reversal_z(px: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Negative z-score of price vs its moving average: high = oversold (expected to bounce)."""
    m = px.rolling(window).mean()
    s = px.rolling(window).std()
    return -(px - m) / s.replace(0, np.nan)


def distance_to_high(px: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    return px / px.rolling(window, min_periods=window // 2).max() - 1
