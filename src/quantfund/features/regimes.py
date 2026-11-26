"""Regime definitions and the blended regime score (SPEC-02 §02.4; Bernut ch4).

Bernut's idea: no single regime method is best, so blend several ("wisdom of crowds") into a score in
[-1, 1]. All methods here are causal. The floor/ceiling method is a single-level, explicitly lagged
version of Bernut's multi-level fractal machinery: a swing extreme at bar i is only *known* at bar i+w.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def breakout(high: pd.DataFrame, low: pd.DataFrame, n: int) -> pd.DataFrame:
    hh = high >= high.rolling(n, min_periods=n).max()
    ll = low <= low.rolling(n, min_periods=n).min()
    sig = pd.DataFrame(np.select([hh & ~ll, ll & ~hh], [1.0, -1.0], np.nan), index=high.index, columns=high.columns)
    return sig.ffill().fillna(0.0)


def turtle(high: pd.DataFrame, low: pd.DataFrame, st: int = 20, lt: int = 50) -> pd.DataFrame:
    s, l_ = breakout(high, low, st), breakout(high, low, lt)
    return pd.DataFrame(np.select([(s == 1) & (l_ == 1), (s == -1) & (l_ == -1)], [1.0, -1.0], 0.0),
                        index=high.index, columns=high.columns)


def ma_crossover(close: pd.DataFrame, st: int = 20, lt: int = 50, kind: str = "sma") -> pd.DataFrame:
    if kind == "ema":
        a = close.ewm(span=st, min_periods=st).mean()
        b = close.ewm(span=lt, min_periods=lt).mean()
    else:
        a, b = close.rolling(st).mean(), close.rolling(lt).mean()
    return np.sign(a - b).fillna(0.0)


def _floor_ceiling_1d(c: np.ndarray, h: np.ndarray, lo: np.ndarray, w: int) -> np.ndarray:
    T = len(c)
    out = np.zeros(T)
    highs: list[float] = []
    lows: list[float] = []
    state = 0.0
    for t in range(2 * w, T):
        i = t - w  # candidate swing bar, confirmable now
        win_h = h[t - 2 * w : t + 1]
        win_l = lo[t - 2 * w : t + 1]
        if np.isfinite(h[i]) and h[i] >= np.nanmax(win_h):
            highs.append(h[i])
        if np.isfinite(lo[i]) and lo[i] <= np.nanmin(win_l):
            lows.append(lo[i])
        if np.isnan(c[t]):
            out[t] = state
            continue
        if len(highs) >= 2 and lows and highs[-1] < highs[-2] and c[t] < lows[-1]:
            state = -1.0  # ceiling: lower high, then break of the last swing low
        elif len(lows) >= 2 and highs and lows[-1] > lows[-2] and c[t] > highs[-1]:
            state = 1.0  # floor: higher low, then break of the last swing high
        out[t] = state
    return out


def floor_ceiling(close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    out = {
        s: _floor_ceiling_1d(close[s].to_numpy(float), high[s].to_numpy(float), low[s].to_numpy(float), window)
        for s in close.columns
    }
    return pd.DataFrame(out, index=close.index)


DEFAULT_WEIGHTS = {
    "bo20": 0.1, "bo50": 0.2, "bo100": 0.1, "tt20_50": 0.2, "sma20_50": 0.2, "ema20_50": 0.2, "fc": 0.25,
}


def all_regimes(ohlc: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    h, l_, c = ohlc["high"], ohlc["low"], ohlc["close"]
    return {
        "bo20": breakout(h, l_, 20),
        "bo50": breakout(h, l_, 50),
        "bo100": breakout(h, l_, 100),
        "tt20_50": turtle(h, l_, 20, 50),
        "sma20_50": ma_crossover(c, 20, 50, "sma"),
        "ema20_50": ma_crossover(c, 20, 50, "ema"),
        "fc": floor_ceiling(c, h, l_, 10),
    }


def regime_score(ohlc: dict[str, pd.DataFrame], weights: dict[str, float] | None = None) -> pd.DataFrame:
    w = weights or DEFAULT_WEIGHTS
    regs = all_regimes(ohlc)
    total = sum(w.values())
    score = sum(regs[k] * v for k, v in w.items()) / total
    return score.where(ohlc["close"].notna())
