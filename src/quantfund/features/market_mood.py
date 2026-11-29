"""Fear and greed composite (SPEC-21 §21.2), built the way CNN describes its index, from public market data.

CNN's index has no public API; this is our own composite and is always labelled as such. Six of CNN's seven
components are reproduced with ETF and index proxies (the put/call ratio needs data we do not have). Each component
is scored as the percentile of today's value within its own trailing 252-session history (0 = most fearful,
100 = most greedy); the score is their mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = ((25, "Extreme fear"), (45, "Fear"), (55, "Neutral"), (75, "Greed"), (100.0001, "Extreme greed"))
COMPONENTS = {
    "momentum": "S&P 500 vs its 125-day average",
    "strength": "net share of scan stocks at 52-week highs minus lows",
    "breadth": "equal-weight (RSP) vs cap-weight (SPY), 20-day return",
    "junk_bond_demand": "high yield (HYG) vs Treasuries (IEF), 20-day return",
    "volatility": "VIX vs its 50-day average (inverted)",
    "safe_haven_demand": "stocks (SPY) vs long Treasuries (TLT), 20-day return",
}


def band(score: float) -> str:
    if not np.isfinite(score):
        return "Unavailable"
    return next(label for hi, label in BANDS if score < hi)


def rolling_percentile(x: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
    """Percentile (0–100) of each value within its trailing window, the value itself included."""
    def pct(a: np.ndarray) -> float:
        if len(a) < 2 or not np.isfinite(a[-1]):
            return np.nan  # a missing value stays missing (never scored as the lowest)
        hist = a[:-1][np.isfinite(a[:-1])]
        return float((hist <= a[-1]).mean() * 100) if len(hist) else np.nan

    return x.rolling(window, min_periods=min_periods).apply(pct, raw=True)


def raw_components(close: pd.DataFrame, scan: list[str] | None = None) -> pd.DataFrame:
    """Raw component values by date (greedy = larger, except volatility which is inverted later)."""
    c = close.sort_index()
    anchor = next((a for a in ("^GSPC", "SPY") if a in c.columns), None)
    if anchor is not None:  # US equity sessions only: weekend rows (crypto, other calendars) are not market days
        c = c[c[anchor].notna()]
    out = {}
    spx = c.get("^GSPC", c.get("SPY"))
    if spx is not None:
        out["momentum"] = spx / spx.rolling(125, min_periods=100).mean() - 1
    names = [s for s in (scan or []) if s in c.columns]
    if len(names) >= 10:
        px = c[names]
        hi, lo = px.rolling(252, min_periods=200).max(), px.rolling(252, min_periods=200).min()
        n = px.notna().sum(axis=1).replace(0, np.nan)
        out["strength"] = ((px >= hi).sum(axis=1) - (px <= lo).sum(axis=1)) / n
    if {"RSP", "SPY"} <= set(c.columns):
        out["breadth"] = c["RSP"].pct_change(20) - c["SPY"].pct_change(20)
    if {"HYG", "IEF"} <= set(c.columns):
        out["junk_bond_demand"] = c["HYG"].pct_change(20) - c["IEF"].pct_change(20)
    if "^VIX" in c.columns:
        vix = c["^VIX"]
        out["volatility"] = vix / vix.rolling(50, min_periods=40).mean() - 1
    if {"SPY", "TLT"} <= set(c.columns):
        out["safe_haven_demand"] = c["SPY"].pct_change(20) - c["TLT"].pct_change(20)
    return pd.DataFrame(out)


def fear_greed(close: pd.DataFrame, scan: list[str] | None = None, window: int = 252) -> dict:
    """AC-21.2.1: components as trailing percentiles, VIX inverted, score = mean of available components."""
    raw = raw_components(close, scan)
    scores = pd.DataFrame({k: rolling_percentile(v, window) for k, v in raw.items()})
    if "volatility" in scores:
        scores["volatility"] = 100 - scores["volatility"]
    composite = scores.mean(axis=1, skipna=True).where(scores.notna().sum(axis=1) >= 3)
    last = composite.dropna()
    if last.empty:
        return {"score": np.nan, "band": "Unavailable", "as_of": None, "components": {}, "history": composite,
                "missing": sorted(set(COMPONENTS) - set(raw.columns))}
    d = last.index[-1]
    return {"score": float(last.iloc[-1]), "band": band(float(last.iloc[-1])), "as_of": d,
            "components": {k: float(scores.loc[d, k]) for k in scores.columns if np.isfinite(scores.loc[d, k])},
            "history": composite, "missing": sorted(set(COMPONENTS) - set(raw.columns))}
