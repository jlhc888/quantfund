"""Evidence store (SPEC-13 §13.1): every document an agent may cite, with a knowledge time.

An agent citation is an ID into this store. The gate resolves each ID and rejects a signal whose evidence is
unknown (``UNRESOLVED_EVIDENCE``), was not yet available at the decision time (``EVIDENCE_AFTER_DECISION``), or —
in backtests — is undated (``UNDATED_EVIDENCE_IN_BACKTEST``). Content is hashed, so an ID pins exact bytes.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Literal, Protocol

import pandas as pd
from pydantic import BaseModel, field_validator


def evidence_id(source: str, uri: str | None, content: bytes | str) -> str:
    c = content.encode() if isinstance(content, str) else content
    return hashlib.sha256(b"\x1f".join([source.encode(), (uri or "").encode(), c])).hexdigest()[:24]


class EvidenceItem(BaseModel):
    evidence_id: str
    source: str
    uri: str | None = None
    kind: Literal["filing", "news", "transcript", "price_snapshot", "other"] = "other"
    published_at: datetime | None = None  # UTC-aware
    available_at: datetime | None = None  # >= published_at + ingest_lag; None = undated
    content_sha256: str

    @field_validator("published_at", "available_at")
    @classmethod
    def _aware(cls, v):
        if v is not None and v.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return v

    @classmethod
    def make(cls, source: str, content: bytes | str, uri: str | None = None, kind: str = "other",
             published_at: datetime | None = None, ingest_lag: timedelta = timedelta(0),
             available_at: datetime | None = None) -> EvidenceItem:
        c = content.encode() if isinstance(content, str) else content
        av = available_at or (published_at + ingest_lag if published_at is not None else None)
        return cls(evidence_id=evidence_id(source, uri, c), source=source, uri=uri, kind=kind,
                   published_at=published_at, available_at=av, content_sha256=hashlib.sha256(c).hexdigest())


class EvidenceStore(Protocol):
    def get(self, ids: list[str]) -> dict[str, EvidenceItem]: ...


class MemoryEvidenceStore:
    def __init__(self, items: list[EvidenceItem] | None = None):
        self._items = {i.evidence_id: i for i in items or []}

    def add(self, item: EvidenceItem) -> str:
        self._items[item.evidence_id] = item
        return item.evidence_id

    def get(self, ids: list[str]) -> dict[str, EvidenceItem]:
        return {i: self._items[i] for i in ids if i in self._items}

    def as_of(self, t) -> list[EvidenceItem]:
        """Items whose knowledge time is ≤ t (undated items are excluded: they cannot be proven past)."""
        t = pd.Timestamp(t)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return [i for i in self._items.values() if i.available_at is not None and pd.Timestamp(i.available_at) <= t]


def evidence_rejection(ids: list[str], store: EvidenceStore, decision_time: datetime,
                       mode: Literal["backtest", "live"] = "backtest") -> str | None:
    """None if every cited ID resolves and was knowable at the decision time; else the rejection reason."""
    if not ids:
        return "INSUFFICIENT_EVIDENCE"
    got = store.get(list(ids))
    if len(got) < len(set(ids)):
        return "UNRESOLVED_EVIDENCE"
    dt = pd.Timestamp(decision_time)
    if dt.tzinfo is None:
        raise ValueError("decision_time must be timezone-aware")
    for it in got.values():
        if it.available_at is None:
            if mode == "backtest":
                return "UNDATED_EVIDENCE_IN_BACKTEST"
            continue
        if pd.Timestamp(it.available_at) > dt:
            return "EVIDENCE_AFTER_DECISION"
    return None
