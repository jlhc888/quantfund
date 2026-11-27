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

from quantfund.data.adapters.base import REGISTRY, Cut, Query, RawPayload, finish_ohlcv, register, run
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
    """One CSV per symbol: date,open,high,low,close,adj_close,volume. Survivorship unknown: only the symbols you
    list, typically today's names."""

    name: ClassVar[str] = "csv"
    survivorship_safe: ClassVar[bool] = False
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
    """Free, unofficial data — research only (Hands-On ch3: pin versions, cross-check a second source). Delisted
    tickers are not served, so any universe built from it is survivorship-biased."""

    name: ClassVar[str] = "yfinance"
    survivorship_safe: ClassVar[bool] = False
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


@register
class CSVUniverseFetcher:
    """Delisting-aware vendor export (SPEC-17 §17.1): ``securities.csv`` lists EVERY security that traded in the
    window, dead ones included, plus one ``prices/{symbol}.csv`` each. The universe is the file, not a symbol list,
    so names cannot be cherry-picked. The panel carries the security master and the delistings table."""

    name: ClassVar[str] = "csv_universe"
    credentials: ClassVar[tuple[str, ...]] = ()
    cut: ClassVar[Cut] = Cut()
    survivorship_safe: ClassVar[bool] = True

    def __init__(self, directory: str | Path = "."):
        self.dir = Path(directory)

    def transform_query(self, params: dict) -> Query:
        return Query.model_validate({**params, "symbols": []})  # the securities file defines the universe

    def extract(self, q: Query, creds: Mapping[str, SecretStr]) -> RawPayload:
        files = {"securities.csv": (self.dir / "securities.csv").read_text()}
        if (self.dir / "ticker_history.csv").exists():
            files["ticker_history.csv"] = (self.dir / "ticker_history.csv").read_text()
        sec = pd.read_csv(io.StringIO(files["securities.csv"]), dtype=str)
        lo, hi = pd.Timestamp(q.start), pd.Timestamp(q.end)
        live = sec[(pd.to_datetime(sec["first_date"]) <= hi)
                   & (pd.to_datetime(sec.get("last_date")).fillna(hi) >= lo)] if "last_date" in sec else sec
        for s in live["symbol"]:
            files[f"prices/{s}.csv"] = (self.dir / "prices" / f"{s}.csv").read_text()
        return RawPayload.make(_bundle(files), url=self.dir.resolve().as_uri())

    def transform(self, q: Query, raw: RawPayload) -> Panel:
        from quantfund.data.secmaster_build import assemble, delistings, from_vendor

        files = json.loads(raw.content)
        sec = pd.read_csv(io.StringIO(files["securities.csv"]), dtype={"symbol": str, "exch_ticker": str, "cik": str})
        hist = pd.read_csv(io.StringIO(files["ticker_history.csv"]), dtype=str) if "ticker_history.csv" in files \
            else None
        frames = []
        for k, text in sorted(files.items()):
            if not k.startswith("prices/"):
                continue
            d = pd.read_csv(io.StringIO(text), parse_dates=["date"])
            d = d[(d["date"] >= pd.Timestamp(q.start)) & (d["date"] <= pd.Timestamp(q.end))]
            frames.append(d.assign(symbol=k[len("prices/"):-len(".csv")])[OHLCV])
        panel = finish_ohlcv(pd.concat(frames, ignore_index=True), self.cut)
        sm, _ = assemble(from_vendor(sec, hist), today=pd.Timestamp(q.end))
        panel.secmaster = sm
        panel.delistings = delistings(sec)
        return panel


def survivorship_safe(source: str) -> bool:
    """Whether a data source can produce a survivorship-safe universe (synthetic data is generated, not selected)."""
    if source == "synthetic":
        return True
    cls = REGISTRY.get(source)
    return bool(getattr(cls, "survivorship_safe", False))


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


class CSVUniverseAdapter(_Facade):
    def __init__(self, directory: str | Path):
        self.fetcher = CSVUniverseFetcher(directory)


# Provider fetchers register themselves on import (SPEC-18); imported here so REGISTRY is complete.
from quantfund.data.providers import equibles as _equibles  # noqa: E402,F401
from quantfund.data.providers import fmp as _fmp  # noqa: E402,F401
