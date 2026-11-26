"""Contract C5 — point-in-time facts (SPEC-09 §09.1; Equibles accession-keyed facts).

Every non-price datum is an EVENT with a knowledge time, and many are revised. Overwriting a value with its
restatement turns a revision into look-ahead, so the table is append-only and keyed by the source document
(``doc_id``, e.g. an EDGAR accession number). Every read is ``as_of(t)``.

Resolution rule for "the" value of a fact at time t (``latest``), among rows already known at t:
  1. the most authoritative source wins (lowest ``source_rank``: 0 audited 10-K/10-Q, 1 8-K/press, 2 vendor);
  2. among equally authoritative rows, the most recently available wins (a restatement supersedes the original
     only from the moment the restatement itself became known).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantfund.core.calendar import close_time_utc

KEY = ["entity", "field", "period_start", "period_end", "dims", "doc_id"]
FACT_KEY = ["entity", "field", "period_start", "period_end", "dims"]  # identity of a fact across documents
# (period_start matters: a fiscal Q4 three-month value and the full-year value share a period_end)
COLUMNS = {
    "entity": "string", "field": "string", "period_start": "datetime64[ns]", "period_end": "datetime64[ns]",
    "value": "float64", "unit": "string", "dims": "string", "source": "string", "doc_id": "string",
    "source_rank": "int64", "event_time": "datetime64[ns, UTC]", "available_at": "datetime64[ns, UTC]",
    "doc_time": "datetime64[ns, UTC]", "ingested_at": "datetime64[ns, UTC]", "parser_version": "int64",
    "raw_value": "float64", "repaired": "bool",
}
REQUIRED = ["entity", "field", "period_end", "value", "source", "doc_id", "available_at"]
DEFAULTS = {"period_start": pd.NaT, "unit": "", "dims": "", "source_rank": 2, "event_time": pd.NaT,
            "doc_time": pd.NaT, "ingested_at": pd.NaT, "parser_version": 1}


class FactTableError(ValueError):
    pass


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True)


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise FactTableError(f"FactTable missing required columns: {missing}")
    df = df.copy()
    for c, v in DEFAULTS.items():
        if c not in df.columns:
            df[c] = v
    if "raw_value" not in df.columns:
        df["raw_value"] = df["value"]
    if "repaired" not in df.columns:
        df["repaired"] = False
    for c in ("period_start", "period_end"):
        s = pd.to_datetime(df[c])
        df[c] = (s.dt.tz_localize(None) if s.dt.tz is not None else s).dt.normalize()
    for c in ("event_time", "available_at", "doc_time", "ingested_at"):
        df[c] = _utc(df[c])
    if df["available_at"].isna().any():
        raise FactTableError("every fact needs an available_at (knowledge time)")
    df = df.astype({k: v for k, v in COLUMNS.items() if k in df.columns})
    df["dims"] = df["dims"].fillna("")
    df["unit"] = df["unit"].fillna("")
    if df.duplicated(KEY).any():
        dup = df[df.duplicated(KEY, keep=False)].head(3)
        raise FactTableError(f"duplicate fact key {KEY}: {dup[KEY].to_dict('records')}")
    return df[list(COLUMNS)].sort_values(["available_at", "entity", "field", "period_end"]).reset_index(drop=True)


@dataclass
class FactTable:
    df: pd.DataFrame

    def __init__(self, df: pd.DataFrame):
        self.df = normalise(df)

    def __len__(self) -> int:
        return len(self.df)

    @classmethod
    def empty(cls) -> FactTable:
        return cls(pd.DataFrame({c: pd.Series(dtype=t) for c, t in COLUMNS.items()}))

    @staticmethod
    def _t(t) -> pd.Timestamp:
        t = pd.Timestamp(t)
        return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")

    def as_of(self, t) -> FactTable:
        """Only rows knowable at time ``t`` (AC-09.1.1)."""
        out = FactTable.__new__(FactTable)
        out.df = self.df[self.df["available_at"] <= self._t(t)].reset_index(drop=True)
        return out

    def append(self, other: FactTable | pd.DataFrame) -> FactTable:
        """Append-only union. A row with an existing key must be byte-identical (re-ingest), never different."""
        new = other.df if isinstance(other, FactTable) else normalise(other)
        both = pd.concat([self.df, new], ignore_index=True)
        dup = both.duplicated(KEY, keep=False)
        if dup.any():
            clash = both[dup].drop_duplicates(subset=[c for c in COLUMNS if c != "ingested_at"])
            if clash.duplicated(KEY).any():
                raise FactTableError("append would overwrite an existing (entity, field, period, dims, doc_id) "
                                     "with a different value: corrections must arrive as a new doc_id")
            both = both.drop_duplicates(KEY, keep="first")
        return FactTable(both)

    @staticmethod
    def _resolve(df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["source_rank", "available_at"], ascending=[True, False], kind="mergesort")
        return df.drop_duplicates(FACT_KEY, keep="first")

    def latest(self, t, field: str | None = None) -> pd.DataFrame:
        """Per (entity, field, period_end, dims): the value as it was known at t (§09.1 resolution rule)."""
        d = self.as_of(t).df
        if field is not None:
            d = d[d["field"] == field]
        return self._resolve(d).sort_values(FACT_KEY).reset_index(drop=True)

    def timeline(self, field: str, dims: str = "") -> pd.DataFrame:
        """For each entity, every moment its 'current' value changes: (entity, available_at, value, period_end,
        doc_id). The current value is the resolved value of the most recent period_end known at that moment."""
        d = self.df[(self.df["field"] == field) & (self.df["dims"] == dims)]
        rows = []
        for ent, g in d.groupby("entity", sort=True):
            best: dict[tuple, tuple] = {}  # (period_end, period_start) -> (rank, value, doc_id)
            for at, grp in g.groupby("available_at", sort=True):
                for r in grp.itertuples(index=False):
                    k = (r.period_end, r.period_start if not pd.isna(r.period_start) else pd.Timestamp.min)
                    cur = best.get(k)
                    if cur is None or r.source_rank <= cur[0]:  # rows arrive in available_at order
                        best[k] = (r.source_rank, r.value, r.doc_id)
                k = max(best)  # most recent period_end (ties: latest start = shortest duration)
                rows.append((ent, at, best[k][1], k[0], best[k][2]))
        return pd.DataFrame(rows, columns=["entity", "available_at", "value", "period_end", "doc_id"])

    def to_wide(self, field: str, dates, staleness_limit=pd.Timedelta("400D"), dims: str = "",
                decision_time=close_time_utc) -> pd.DataFrame:
        """date × entity. Cell (d, e) = latest value known at the decision time of d (session close) for the most
        recent period_end; NaN if that period ended more than ``staleness_limit`` before d. Causal by construction
        (AC-09.1.4): only rows with available_at <= decision_time(d) can reach row d."""
        dates = pd.DatetimeIndex(dates)
        tl = self.timeline(field, dims)
        out = pd.DataFrame(np.nan, index=dates, columns=sorted(tl["entity"].unique()) if len(tl) else [])
        if tl.empty:
            return out
        ns = "datetime64[ns, UTC]"
        left = pd.DataFrame({"date": dates, "t": pd.DatetimeIndex([decision_time(d) for d in dates]).astype(ns)})
        tl = tl.assign(available_at=tl["available_at"].astype(ns), period_end=tl["period_end"].astype("datetime64[ns]"))
        left["date"] = left["date"].astype("datetime64[ns]")
        for ent, g in tl.groupby("entity"):
            m = pd.merge_asof(left, g.sort_values("available_at"), left_on="t", right_on="available_at",
                              direction="backward")
            v = m["value"].where(m["date"] - m["period_end"] <= staleness_limit)
            out[ent] = v.to_numpy()
        return out

    # ---------------------------------------------------------------- persistence (AC-09.1.5)
    def write(self, store, name: str, meta: dict | None = None) -> int:
        return store.write(name, self.df, {"contract": "C5", **(meta or {})})

    @classmethod
    def read(cls, store, name: str, version: int | None = None) -> FactTable:
        return cls(store.read(name, version))


def append_only_issues(previous: pd.DataFrame | FactTable, current: pd.DataFrame | FactTable) -> list[tuple[str, str]]:
    """PIT guard between two stored versions: every previously stored row must survive unchanged. A vanished or
    altered row is how a restatement overwrite shows up (archetype ``restatement_overwrite``)."""
    p = previous.df if isinstance(previous, FactTable) else normalise(previous)
    c = current.df if isinstance(current, FactTable) else normalise(current)
    cols = [k for k in COLUMNS if k not in ("ingested_at",)]
    m = p[cols].merge(c[cols], on=KEY, how="left", suffixes=("", "_new"), indicator=True)
    out = []
    for r in m[m["_merge"] == "left_only"].head(20).itertuples(index=False):
        out.append(("restatement_overwrite", f"{r.entity} {r.field} {r.period_end.date()} doc {r.doc_id} removed"))
    both = m[m["_merge"] == "both"]
    changed = both[(both["value"] != both["value_new"]) | (both["available_at"] != both["available_at_new"])]
    for r in changed.head(20).itertuples(index=False):
        out.append(("restatement_overwrite", f"{r.entity} {r.field} {r.period_end.date()} doc {r.doc_id} altered"))
    return out


def doc_time_issues(ft: FactTable) -> list[tuple[str, str]]:
    """A fact cannot be known before its primary-source timestamp (EDGAR acceptance). Archetype
    ``available_at_shift`` on facts."""
    d = ft.df[ft.df["doc_time"].notna() & (ft.df["available_at"] < ft.df["doc_time"])]
    return [("fact_before_doc_time", f"{r.entity} {r.field} doc {r.doc_id}: available_at {r.available_at} < "
             f"doc_time {r.doc_time}") for r in d.head(50).itertuples(index=False)]
