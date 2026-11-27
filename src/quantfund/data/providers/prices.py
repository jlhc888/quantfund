"""Rebuild contract-C1 bars from provider bars (SPEC-18 principle 2).

C1 needs RAW open/high/low/close/volume (what traded that day) and an adjusted close (splits and dividends). Both
FMP and Equibles serve split-adjusted bars. A split with ratio R = numerator / denominator (4:1 → R = 4) divides
every earlier price by R, so raw(t) = adjusted(t) × Π R over splits effective after t, and raw volume divides by the
same product. Whether a series really is split-adjusted is checked per split from the price jump across its
effective date (``detect_split_adjusted``): a raw series drops by ≈ R that day, an adjusted one does not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]


def detect_split_adjusted(close: pd.Series, splits: pd.DataFrame) -> pd.Series:
    """Per split (index = effective date): True if the close series is already adjusted for it. Splits without a
    bar on both sides are assumed adjusted (the documented provider default) and reported as such."""
    close = close.dropna().sort_index()
    out = {}
    for d, r in splits.set_index("date")["ratio"].items():
        before = close[close.index < d]
        after = close[close.index >= d]
        if before.empty or after.empty or not np.isfinite(r) or r <= 0 or r == 1:
            out[d] = True
            continue
        jump = np.log(before.iloc[-1] / after.iloc[0])
        out[d] = abs(jump) < abs(jump - np.log(r))
    return pd.Series(out, dtype=bool)


def split_factor(dates: pd.DatetimeIndex, splits: pd.DataFrame, adjusted: pd.Series | None = None) -> pd.Series:
    """Π ratio over (adjusted) splits effective strictly after each date."""
    f = pd.Series(1.0, index=dates)
    for _, s in splits.iterrows():
        if adjusted is not None and not bool(adjusted.get(s["date"], True)):
            continue
        f[dates < s["date"]] *= float(s["ratio"])
    return f


def to_raw(bars: pd.DataFrame, splits: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """bars: date, open, high, low, close, adj_close, volume (split-adjusted). splits: date, ratio.
    Returns (raw bars, per-split adjusted flags)."""
    b = bars.sort_values("date").reset_index(drop=True)
    if splits is None or splits.empty:
        return b, pd.Series(dtype=bool)
    sp = splits.assign(date=pd.to_datetime(splits["date"])).sort_values("date")
    adj = detect_split_adjusted(b.set_index("date")["close"], sp)
    f = split_factor(pd.DatetimeIndex(b["date"]), sp, adj).to_numpy()
    for c in ("open", "high", "low", "close"):
        b[c] = b[c] * f
    b["volume"] = b["volume"] / f
    return b, adj
