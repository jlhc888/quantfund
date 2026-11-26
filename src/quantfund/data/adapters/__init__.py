"""Data adapters (SPEC-01 §01.6, SPEC-09 §09.4). Vendor formats never leak past this boundary.

Vendors are implemented as three-stage fetchers (``base.py``). ``DataAdapter.fetch`` remains as a façade so
existing callers keep working.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Protocol

import pandas as pd
from pydantic import SecretStr

from quantfund.data.adapters.base import Cut, Query, RawPayload, finish_ohlcv, register, run
from quantfund.data.panel import Panel

OHLCV = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]


class DataAdapter(Protocol):
    def fetch(self, symbols: list[str], start: str, end: str) -> Panel: ...


def _bundle(frames: dict[str, str]) -> bytes:
    """Raw payload for per-symbol CSV vendors: {symbol: csv text}, canonical JSON."""
    return json.dumps(frames, sort_keys=True).encode()


def _unbundle(q: Query, raw: RawPayload, cut: Cut) -> Panel:
    frames = []
    for s, text in json.loads(raw.content).items():
        d = pd.read_csv(io.StringIO(text), parse_dates=["date"])
        d = d[(d["date"] >= pd.Timestamp(q.start)) & (d["date"] <= pd.Timestamp(q.end))].assign(symbol=s)
        frames.append(d[OHLCV])
    return finish_ohlcv(pd.concat(frames, ignore_index=True), cut)


@register
class CSVFetcher:
    """One CSV per symbol: date,open,high,low,close,adj_close,volume."""

    name: ClassVar[str] = "csv"
    credentials: ClassVar[tuple[str, ...]] = ()
    cut: ClassVar[Cut] = Cut()

    def __init__(self, directory: str | Path = "."):
        self.dir = Path(directory)

    def transform_query(self, params: dict) -> Query:
        return Query.model_validate(params)

    def extract(self, q: Query, creds: Mapping[str, SecretStr]) -> RawPayload:
        frames = {s: (self.dir / f"{s}.csv").read_text() for s in q.symbols}
        return RawPayload.make(_bundle(frames), url=self.dir.resolve().as_uri())

    def transform(self, q: Query, raw: RawPayload) -> Panel:
        return _unbundle(q, raw, self.cut)


@register
class YFinanceFetcher:
    """Free, unofficial data — research only (Hands-On ch3: pin versions, cross-check a second source)."""

    name: ClassVar[str] = "yfinance"
    credentials: ClassVar[tuple[str, ...]] = ()
    cut: ClassVar[Cut] = Cut()

    def transform_query(self, params: dict) -> Query:
        return Query.model_validate(params)

    def extract(self, q: Query, creds: Mapping[str, SecretStr]) -> RawPayload:  # pragma: no cover - network
        try:
            import yfinance as yf
        except ImportError as e:
            raise ImportError("install the 'data' extra: uv sync --extra data") from e
        end = (pd.Timestamp(q.end) + pd.Timedelta(days=1)).date()  # yfinance's end is exclusive
        raw = yf.download(q.symbols, start=q.start, end=end, auto_adjust=False, progress=False, group_by="ticker")
        frames = {}
        for s in q.symbols:
            d = raw[s] if len(q.symbols) > 1 else raw
            d = d.rename(columns=str.lower).rename(columns={"adj close": "adj_close"}).dropna(subset=["close"])
            d = d.reset_index().rename(columns={"Date": "date"})
            frames[s] = d[[c for c in OHLCV if c != "symbol"]].to_csv(index=False)
        return RawPayload.make(_bundle(frames), url="yfinance://download")

    def transform(self, q: Query, raw: RawPayload) -> Panel:
        return _unbundle(q, raw, self.cut)


class _Facade:
    fetcher: object

    def fetch(self, symbols: list[str], start: str, end: str, now: datetime | None = None) -> Panel:
        return run(self.fetcher, {"symbols": symbols, "start": start, "end": end}, now=now or datetime.now(UTC))


class CSVAdapter(_Facade):
    def __init__(self, directory: str | Path):
        self.fetcher = CSVFetcher(directory)


class YFinanceAdapter(_Facade):
    def __init__(self):
        self.fetcher = YFinanceFetcher()
