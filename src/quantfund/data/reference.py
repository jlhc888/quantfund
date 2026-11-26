"""Reference & classification data — contract C1b (SPEC-09 §09.3).

Sector, industry, shares outstanding and country are slowly-changing facts with validity intervals AND a
knowledge time. A classical trap (toraniko, most open factor models): applying TODAY's GICS sector to all of
history. That leaks the future (firms are reclassified after they change) and is labelled here honestly as
``pit_quality = "snapshot"``. Snapshot data emits a forensics WARN and blocks G4 promotion for any strategy
that neutralises on it unless the pre-registration explicitly waives it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.core.calendar import close_time_utc

FIELDS = ("sector", "industry", "subindustry", "shares_out", "country")
QUALITY = ("pit", "snapshot", "synthetic")
COLUMNS = ["entity", "field", "value", "valid_from", "valid_to", "available_at", "source", "pit_quality"]


class ReferenceError_(ValueError):
    pass


class ReferenceData:
    def __init__(self, df: pd.DataFrame):
        missing = [c for c in ("entity", "field", "value", "valid_from", "available_at") if c not in df.columns]
        if missing:
            raise ReferenceError_(f"reference data missing columns: {missing}")
        df = df.copy()
        for c, v in (("valid_to", pd.NaT), ("source", ""), ("pit_quality", "pit")):
            if c not in df.columns:
                df[c] = v
        if bad := set(df["field"]) - set(FIELDS):
            raise ReferenceError_(f"unknown reference fields {bad}")
        if bad := set(df["pit_quality"]) - set(QUALITY):
            raise ReferenceError_(f"unknown pit_quality {bad}")
        df["valid_from"] = pd.to_datetime(df["valid_from"]).dt.normalize()
        df["valid_to"] = pd.to_datetime(df["valid_to"]).dt.normalize()
        df["available_at"] = pd.to_datetime(df["available_at"], utc=True)
        df["entity"] = df["entity"].astype(str)
        self.df = df[COLUMNS].sort_values(["available_at", "entity", "field", "valid_from"]).reset_index(drop=True)

    def as_of(self, t) -> ReferenceData:
        t = pd.Timestamp(t)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        out = ReferenceData.__new__(ReferenceData)
        out.df = self.df[self.df["available_at"] <= t].reset_index(drop=True)
        return out

    def value_on(self, field: str, dates, decision_time=close_time_utc, numeric: bool | None = None) -> pd.DataFrame:
        """date × entity: the record valid on d AND known by the decision time of d. When a record was restated,
        the most recently known one wins — but only from the moment it became known."""
        dates = pd.DatetimeIndex(dates)
        dt = pd.DatetimeIndex([decision_time(d) for d in dates])
        d = self.df[self.df["field"] == field]
        numeric = field == "shares_out" if numeric is None else numeric
        ents = sorted(d["entity"].unique())
        out = pd.DataFrame(np.nan if numeric else None, index=dates, columns=ents, dtype=float if numeric else object)
        for r in d.itertuples(index=False):  # sorted by available_at: later knowledge overwrites earlier
            m = (dates >= r.valid_from) & (pd.isna(r.valid_to) | (dates < r.valid_to)) & (dt >= r.available_at)
            if m.any():
                out.loc[m, r.entity] = float(r.value) if numeric else r.value
        return out

    def quality(self, field: str) -> set[str]:
        return set(self.df.loc[self.df["field"] == field, "pit_quality"])

    def quality_issues(self) -> list[tuple[str, str, str]]:
        """(severity, check, detail). Snapshot data applied to history is a forensics WARN (AC-09.3.2)."""
        out = []
        for f in sorted(self.df["field"].unique()):
            if "snapshot" in self.quality(f):
                out.append(("WARN", "snapshot_reference", f"{f}: snapshot-quality classification applied to history"))
        return out


def reference_gate(ref: ReferenceData, fields_used: list[str], waived: bool = False) -> tuple[bool, str]:
    """G4 promotion gate: a strategy that neutralises on snapshot-quality reference data is not promotable unless
    its pre-registration explicitly waives this (SPEC-09 §09.3)."""
    snap = [f for f in fields_used if "snapshot" in ref.quality(f)]
    if not snap:
        return True, "all reference inputs are point-in-time"
    if waived:
        return True, f"snapshot reference data waived by prereg: {snap}"
    return False, f"snapshot-quality reference data used: {snap} (waive in the prereg or obtain PIT data)"


def market_cap(panel, ref: ReferenceData, secmaster=None) -> pd.DataFrame:
    """date × symbol market cap = raw close × shares_out valid and known on that date. Symbols are mapped to
    entities through the security master when given (else symbol == entity)."""
    close = panel.field("close")
    sh = ref.value_on("shares_out", close.index)
    if secmaster is None:
        return close * sh.reindex(columns=close.columns)
    long = close.stack().rename("close").reset_index()
    long.columns = ["date", "symbol", "close"]
    long["entity"] = secmaster.resolve_many("ticker", long["symbol"], long["date"]).to_numpy()
    shl = sh.stack().rename("shares").reset_index()
    shl.columns = ["date", "entity", "shares"]
    m = long.merge(shl, on=["date", "entity"], how="left")
    return (m.assign(mcap=m["close"] * m["shares"]).pivot(index="date", columns="symbol", values="mcap")
            .reindex(index=close.index, columns=close.columns))
