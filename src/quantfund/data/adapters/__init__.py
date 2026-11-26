"""Data adapters (SPEC-01 §01.6). Vendor formats never leak past this boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

from quantfund.core.calendar import close_time_utc
from quantfund.data.panel import Panel


class DataAdapter(Protocol):
    def fetch(self, symbols: list[str], start: str, end: str) -> Panel: ...


def _finish(df: pd.DataFrame) -> Panel:
    df["adj_factor"] = (df["adj_close"] / df["close"]).fillna(1.0)
    df["available_at"] = [close_time_utc(pd.Timestamp(d)) for d in df["date"]]
    return Panel(df)


class CSVAdapter:
    """One CSV per symbol: date,open,high,low,close,adj_close,volume."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)

    def fetch(self, symbols: list[str], start: str, end: str) -> Panel:
        frames = []
        for s in symbols:
            d = pd.read_csv(self.dir / f"{s}.csv", parse_dates=["date"])
            d = d[(d["date"] >= start) & (d["date"] <= end)].assign(symbol=s)
            frames.append(d)
        return _finish(pd.concat(frames, ignore_index=True))


class YFinanceAdapter:
    """Free, unofficial data — research only (Hands-On ch3: pin versions, cross-check a second source)."""

    def fetch(self, symbols: list[str], start: str, end: str) -> Panel:
        try:
            import yfinance as yf
        except ImportError as e:  # pragma: no cover
            raise ImportError("install the 'data' extra: uv sync --extra data") from e
        raw = yf.download(symbols, start=start, end=end, auto_adjust=False, progress=False, group_by="ticker")
        frames = []
        for s in symbols:
            d = raw[s] if len(symbols) > 1 else raw
            d = d.rename(columns=str.lower).rename(columns={"adj close": "adj_close"}).dropna(subset=["close"])
            d = d.reset_index().rename(columns={"Date": "date"}).assign(symbol=s)
            frames.append(d[["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]])
        return _finish(pd.concat(frames, ignore_index=True))
