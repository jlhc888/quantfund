"""Point-in-time snapshots (SPEC-13 §13.2): the ONLY thing an agent sees.

* numbers are pre-computed in Python (the model never does arithmetic on raw filings);
* the rendered text carries NO dates — so two dates with identical information produce the identical prompt and
  one cached call, and the model gets no calendar hint to recall what happened next;
* ``content_hash`` covers content + data version, not ``as_of``;
* every snapshot lists the evidence IDs (filings, price bar) it was built from; the agent may cite only those;
* ``masked=True`` replaces the ticker with a neutral label (contamination measurement, development only).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantfund.core.calendar import close_time_utc
from quantfund.data.evidence import EvidenceItem, MemoryEvidenceStore


@dataclass
class FundamentalSnapshot:
    symbol: str
    as_of: pd.Timestamp
    metrics: dict[str, float]
    evidence: list[str]
    data_version: str = "v1"
    masked: bool = False
    kind: str = "fundamental"
    extra_text: str = field(default="", repr=False)

    def facts(self) -> dict[str, float]:
        return dict(self.metrics)

    def evidence_ids(self) -> list[str]:
        return list(self.evidence)

    def render(self) -> str:
        name = "Company A" if self.masked else self.symbol
        lines = [f"Company: {name}", "Metrics (pre-computed, point-in-time):"]
        for k in sorted(self.metrics):
            v = self.metrics[k]
            lines.append(f"- {k}: {'n/a' if v is None or not np.isfinite(v) else f'{v:.4g}'}")
        lines.append("Evidence you may cite (ids): " + ", ".join(self.evidence))
        if self.extra_text:
            lines.append(self.extra_text)
        return "\n".join(lines)

    def content_hash(self) -> str:
        return hashlib.sha256((self.data_version + "\n" + self.render()).encode()).hexdigest()


def evidence_from_facts(panel) -> MemoryEvidenceStore:
    """One evidence item per source document (filing) in panel.facts, plus nothing undated."""
    store = MemoryEvidenceStore()
    facts = getattr(panel, "facts", None) or {}
    for name, obj in facts.items():
        df = obj.df if hasattr(obj, "df") else obj
        if df is None or not len(df) or "doc_id" not in df.columns:
            continue
        for doc, g in df.groupby("doc_id"):
            av = pd.Timestamp(g["available_at"].min()).ceil("us")  # round knowledge time up, never down
            store.add(EvidenceItem.make(source=name, content=str(doc), uri=str(doc), kind="filing",
                                        published_at=av.to_pydatetime(), available_at=av.to_pydatetime()))
    return store


def price_evidence(symbol: str, day: pd.Timestamp, close: float) -> EvidenceItem:
    t = close_time_utc(pd.Timestamp(day)).ceil("us")
    return EvidenceItem.make(source="prices", content=f"{symbol}:{close:.6g}", uri=f"{symbol}@bar",
                             kind="price_snapshot", published_at=t.to_pydatetime(), available_at=t.to_pydatetime())


class FundamentalSnapshotBuilder:
    """Pre-computes causal features over the whole panel once, then cuts a snapshot per (date, symbol)."""

    METRICS = ("gross_profitability", "revenue_growth_yoy", "ret_63d", "ret_252d", "vol_63d", "insider_buyers_90d")

    def __init__(self, panel, evidence: MemoryEvidenceStore | None = None, masked: bool = False):
        from quantfund.features.fundamental import gross_profitability, insider_features

        self.panel, self.masked = panel, masked
        self.evidence = evidence or evidence_from_facts(panel)
        px = panel.field("close", adjusted=True)
        r = px.pct_change(fill_method=None)
        self.closes = panel.field("close")
        self.frames: dict[str, pd.DataFrame] = {"ret_63d": px / px.shift(63) - 1, "ret_252d": px / px.shift(252) - 1,
                                                "vol_63d": r.rolling(63, min_periods=42).std() * np.sqrt(252)}
        facts = getattr(panel, "facts", None) or {}
        if "fundamentals" in facts:
            from quantfund.data.fundamentals import ttm
            from quantfund.features.fundamental import to_symbols

            self.frames["gross_profitability"] = gross_profitability(panel)
            rev = to_symbols(ttm(facts["fundamentals"], "fund:revenue", panel.dates), panel)
            self.frames["revenue_growth_yoy"] = rev / rev.shift(252) - 1
        if "form4" in facts:
            self.frames["insider_buyers_90d"] = insider_features(panel)[0]
        self._docs = self._doc_index(facts)

    def _doc_index(self, facts) -> pd.DataFrame:
        rows = []
        sm = getattr(self.panel, "secmaster", None)
        for name, obj in facts.items():
            df = obj.df if hasattr(obj, "df") else obj
            if df is None or not len(df) or "entity" not in df.columns:
                continue
            g = df.groupby(["entity", "doc_id"])["available_at"].min().reset_index()
            g["dataset"] = name
            rows.append(g)
        out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["entity", "doc_id", "available_at"])
        out["available_at"] = pd.to_datetime(out["available_at"], utc=True)
        self._sm = sm
        return out

    def __call__(self, day: pd.Timestamp, symbol: str) -> FundamentalSnapshot | None:
        day = pd.Timestamp(day)
        if symbol not in self.closes.columns or not np.isfinite(self.closes.at[day, symbol]):
            return None
        metrics = {k: float(f.at[day, symbol]) if symbol in f.columns and day in f.index else float("nan")
                   for k, f in self.frames.items()}
        t = close_time_utc(day)
        ent = self._sm.resolve("ticker", symbol, day) if self._sm is not None else symbol
        docs = self._docs[(self._docs["entity"] == ent) & (self._docs["available_at"] <= t)]
        docs = docs.sort_values("available_at").groupby("dataset").tail(2)  # most recent filings per dataset
        ids = []
        for d in docs.itertuples():
            at = pd.Timestamp(d.available_at).ceil("us").to_pydatetime()  # never earlier than the fact
            item = EvidenceItem.make(source=d.dataset, content=str(d.doc_id), uri=str(d.doc_id), kind="filing",
                                     published_at=at, available_at=at)
            ids.append(self.evidence.add(item))
        ids.append(self.evidence.add(price_evidence(symbol, day, float(self.closes.at[day, symbol]))))
        return FundamentalSnapshot(symbol=symbol, as_of=day, metrics=metrics, evidence=sorted(ids), masked=self.masked)
