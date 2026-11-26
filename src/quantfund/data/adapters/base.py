"""Three-stage fetcher pattern with a raw archive (SPEC-09 §09.4; OpenBB TET, findatapy "cut").

    transform_query(params) -> Query        validate inputs (pydantic, extra="forbid")
    extract(query, creds)   -> RawPayload   ALL I/O lives here; the bytes are archived verbatim
    transform(query, raw)   -> Panel | FactTable   PURE: same bytes in, same dataset out

Why: a vendor silently revises history. If we keep the exact bytes we were served, any stored dataset can be
re-derived (AC-09.4.2), a parser bug can be fixed and replayed, and a dispute with the vendor is settled by the
sha256. Knowledge time is created at this boundary: ``available_at = cut + publication_lag`` where the cut is the
observation time of the bar (session close, New York). A bar whose cut is still in the future is a partial bar and
is dropped and logged, never used (AC-09.4.4).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import socket
from collections.abc import Iterator, Mapping
from datetime import UTC, date, datetime
from typing import ClassVar, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, SecretStr

from quantfund.core.calendar import close_time_utc
from quantfund.core.hashing import frame_hash
from quantfund.data.facts import FactTable
from quantfund.data.panel import Panel

log = logging.getLogger(__name__)


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbols: list[str] = []
    start: date
    end: date


class RawPayload(BaseModel):
    content: bytes
    fetched_at: datetime
    url: str
    sha256: str

    @classmethod
    def make(cls, content: bytes, url: str, fetched_at: datetime | None = None) -> RawPayload:
        return cls(content=content, url=url, fetched_at=fetched_at or datetime.now(UTC),
                   sha256=hashlib.sha256(content).hexdigest())


class Cut(BaseModel):
    """Observation time of a daily series (findatapy 'cut'): session close in New York by default."""

    hour: int = 16
    minute: int = 0
    tz: str = "America/New_York"
    publication_lag: pd.Timedelta = pd.Timedelta(minutes=15)
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def at(self, day) -> pd.Timestamp:
        local = pd.Timestamp(pd.Timestamp(day).date()).tz_localize(self.tz)
        return (local + pd.Timedelta(hours=self.hour, minutes=self.minute)).tz_convert("UTC")


class Fetcher(Protocol):
    name: ClassVar[str]
    credentials: ClassVar[tuple[str, ...]]
    cut: ClassVar[Cut]

    def transform_query(self, params: dict) -> Query: ...
    def extract(self, q: Query, creds: Mapping[str, SecretStr]) -> RawPayload: ...
    def transform(self, q: Query, raw: RawPayload) -> Panel | FactTable: ...


REGISTRY: dict[str, type] = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


def partial_bar_guard(panel: Panel, cut: Cut, now: datetime) -> Panel:
    """Drop bars whose observation time (cut) is after ``now`` — e.g. today's bar fetched intraday."""
    df = panel.frame
    cuts = pd.DatetimeIndex([cut.at(d) for d in df["date"]])
    bad = cuts > pd.Timestamp(now).tz_convert("UTC")
    if bad.any():
        log.warning("partial-bar guard: dropped %d bar(s) not yet closed at %s (e.g. %s %s)", int(bad.sum()), now,
                    df.loc[bad, "symbol"].iloc[0], df.loc[bad, "date"].iloc[0].date())
        return Panel(df.loc[~bad].reset_index(drop=True))
    return panel


def _frame(out: Panel | FactTable) -> pd.DataFrame:
    return out.frame if isinstance(out, Panel) else out.df


def run(fetcher: Fetcher, params: dict, store=None, name: str | None = None, archive_raw: bool = True,
        creds: Mapping[str, SecretStr] | None = None, now: datetime | None = None) -> Panel | FactTable:
    """transform_query -> extract -> transform -> partial-bar guard -> (store data + raw bytes + lineage)."""
    now = now or datetime.now(UTC)
    missing = [c for c in getattr(fetcher, "credentials", ()) if not (creds or {}).get(c)]
    if missing:
        raise PermissionError(f"{fetcher.name}: missing credentials {missing}")
    q = fetcher.transform_query(params)
    raw = fetcher.extract(q, creds or {})
    out = fetcher.transform(q, raw)
    if isinstance(out, Panel):
        out = partial_bar_guard(out, fetcher.cut, now)
    if store is not None:
        meta = {"fetcher": fetcher.name, "query": json.loads(q.model_dump_json()), "raw_sha256": raw.sha256,
                "raw_url": raw.url, "fetched_at": raw.fetched_at.isoformat(), "guard_now": now.isoformat(),
                "contract": "C1" if isinstance(out, Panel) else "C5", "source": fetcher.name}
        att = {"raw.bin": raw.content, "raw.json": json.dumps({"url": raw.url, "fetched_at": raw.fetched_at.isoformat(),
                                                              "sha256": raw.sha256}).encode()} if archive_raw else None
        store.write(name or fetcher.name, _frame(out), meta, attachments=att)
    return out


def reproduce(store, name: str, fetcher: Fetcher, version: int | None = None) -> tuple[bool, str]:
    """Re-transform the archived raw bytes (no I/O) and compare with the stored dataset (AC-09.4.2)."""
    meta = store.meta(name, version)
    blob = store.attachment(name, "raw.bin", version)
    info = json.loads(store.attachment(name, "raw.json", version))
    if hashlib.sha256(blob).hexdigest() != meta["raw_sha256"]:
        return False, "archived raw payload does not match its recorded sha256"
    raw = RawPayload(content=blob, url=info["url"], fetched_at=datetime.fromisoformat(info["fetched_at"]),
                     sha256=meta["raw_sha256"])
    q = fetcher.transform_query(meta["query"])
    with no_network():
        out = fetcher.transform(q, raw)
    if isinstance(out, Panel):
        out = partial_bar_guard(out, fetcher.cut, datetime.fromisoformat(meta["guard_now"]))
    h = frame_hash(_frame(out).reset_index(drop=True))
    return h == meta["content_hash"], f"re-derived {h} vs stored {meta['content_hash']}"


@contextlib.contextmanager
def no_network() -> Iterator[None]:
    """Block socket creation: proves ``transform`` does no I/O (AC-09.4.1)."""
    real = socket.socket

    def guard(*a, **k):
        raise RuntimeError("network access inside a pure transform")

    socket.socket = guard  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket = real  # type: ignore[assignment]


def conformance(fetcher: Fetcher, fixture: RawPayload, params: dict) -> None:
    """Shared fetcher test (AC-09.4.3): pure, deterministic transform; valid contract output; knowledge time at or
    after the cut + publication lag."""
    q = fetcher.transform_query(params)
    with no_network():
        a = fetcher.transform(q, fixture)
        b = fetcher.transform(q, fixture)
    fa, fb = _frame(a), _frame(b)
    assert frame_hash(fa) == frame_hash(fb), "transform is not deterministic"
    assert len(fa) > 0, "fixture produced no rows"
    if isinstance(a, Panel):
        cuts = pd.DatetimeIndex([fetcher.cut.at(d) for d in fa["date"]])
        assert (fa["available_at"].to_numpy() >= (cuts + fetcher.cut.publication_lag).to_numpy()).all(), \
            "available_at before cut + publication lag"
        assert fa["date"].between(pd.Timestamp(q.start), pd.Timestamp(q.end)).all(), "rows outside the query window"
    else:
        assert isinstance(a, FactTable)


def finish_ohlcv(df: pd.DataFrame, cut: Cut) -> Panel:
    """Vendor OHLCV (date, symbol, open, high, low, close, adj_close, volume) -> contract C1."""
    df = df.copy()
    df["adj_factor"] = (df["adj_close"] / df["close"]).fillna(1.0)
    df["available_at"] = [cut.at(d) + cut.publication_lag for d in df["date"]]
    return Panel(df)


__all__ = ["Cut", "Fetcher", "Query", "RawPayload", "REGISTRY", "close_time_utc", "conformance", "finish_ohlcv",
           "no_network", "partial_bar_guard", "register", "reproduce", "run"]
