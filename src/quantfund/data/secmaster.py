"""Point-in-time security master (SPEC-09 §09.2).

Identifiers change: tickers are reassigned, CUSIPs change on reorganisations, firms die. Joining history through
TODAY's mapping attaches the past to the wrong entity or silently drops dead firms (survivorship). Every join goes
through ``resolve(id_type, id_value, on)`` against validity intervals ``[valid_from, valid_to)``. There is no
nearest-match fallback: a date outside every interval resolves to None.
"""

from __future__ import annotations

import pandas as pd

# "ticker" is the symbol the price panel uses: unique for all time (a vendor's permanent symbol, e.g. "ABC1" for a
# dead company whose ticker was later reused). "exch_ticker" is the exchange ticker as traded on a date, which can be
# reused by a different company; external data (Form 4, Congress, screeners) joins through it (SPEC-17 §17.1).
ID_TYPES = ("ticker", "exch_ticker", "cik", "cusip", "isin", "figi")
COLUMNS = ["entity", "id_type", "id_value", "valid_from", "valid_to", "source"]


class SecurityMasterError(ValueError):
    pass


def overlap_issues(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Two entities holding the same (id_type, id_value) at the same time is impossible (AC-09.2.3)."""
    out = []
    end = df["valid_to"].astype("datetime64[ns]").fillna(pd.Timestamp.max)
    d = df.assign(end_=end).sort_values(["id_type", "id_value", "valid_from"])
    for (t, v), g in d.groupby(["id_type", "id_value"], sort=False):
        prev_end, prev_ent = None, None
        for r in g.itertuples(index=False):
            if prev_end is not None and r.valid_from < prev_end:
                out.append(("id_overlap", f"{t}={v}: {prev_ent} and {r.entity} overlap from {r.valid_from.date()}"))
            if prev_end is None or r.end_ > prev_end:
                prev_end, prev_ent = r.end_, r.entity
    return out


class SecurityMaster:
    def __init__(self, df: pd.DataFrame):
        missing = [c for c in COLUMNS[:4] if c not in df.columns]
        if missing:
            raise SecurityMasterError(f"security master missing columns: {missing}")
        df = df.copy()
        if "valid_to" not in df.columns:
            df["valid_to"] = pd.NaT
        if "source" not in df.columns:
            df["source"] = ""
        bad = set(df["id_type"]) - set(ID_TYPES)
        if bad:
            raise SecurityMasterError(f"unknown id types {bad}")
        df["valid_from"] = pd.to_datetime(df["valid_from"]).dt.normalize()
        df["valid_to"] = pd.to_datetime(df["valid_to"]).dt.normalize()
        df["id_value"] = df["id_value"].astype(str)
        df["entity"] = df["entity"].astype(str)
        if (df["valid_to"].notna() & (df["valid_to"] <= df["valid_from"])).any():
            raise SecurityMasterError("valid_to must be after valid_from")
        if issues := overlap_issues(df):
            raise SecurityMasterError("; ".join(d for _, d in issues[:5]))
        self.df = df[COLUMNS].sort_values(["id_type", "id_value", "valid_from"]).reset_index(drop=True)

    @staticmethod
    def _live(df: pd.DataFrame, on) -> pd.DataFrame:
        on = pd.Timestamp(on).normalize()
        return df[(df["valid_from"] <= on) & (df["valid_to"].isna() | (on < df["valid_to"]))]

    def resolve(self, id_type: str, id_value: str, on) -> str | None:
        d = self._live(self.df[(self.df["id_type"] == id_type) & (self.df["id_value"] == str(id_value))], on)
        return None if d.empty else str(d["entity"].iloc[0])

    def ids(self, entity: str, id_type: str, on) -> list[str]:
        d = self._live(self.df[(self.df["entity"] == entity) & (self.df["id_type"] == id_type)], on)
        return sorted(d["id_value"])

    def entities(self, on, id_type: str = "ticker") -> list[str]:
        """Entities with a live identifier of ``id_type`` on ``on`` (the investable universe as it was)."""
        return sorted(self._live(self.df[self.df["id_type"] == id_type], on)["entity"].unique())

    def resolve_many(self, id_type: str, values: pd.Series, dates: pd.Series) -> pd.Series:
        """Vectorised resolve for (value, date) pairs, e.g. a Panel's (symbol, date). Unresolved -> None."""
        d = self.df[self.df["id_type"] == id_type]
        q = pd.DataFrame({"id_value": values.astype(str).to_numpy(), "date": pd.to_datetime(dates).to_numpy()})
        q["_i"] = range(len(q))
        m = q.merge(d, on="id_value", how="left")
        ok = (m["valid_from"] <= m["date"]) & (m["valid_to"].isna() | (m["date"] < m["valid_to"]))
        hit = m[ok].drop_duplicates("_i").set_index("_i")["entity"]
        out = pd.Series(hit.reindex(range(len(q))).to_numpy(), index=values.index, dtype=object)
        return out.where(out.notna(), None)

    def attach(self, panel_frame: pd.DataFrame, id_type: str = "ticker") -> pd.DataFrame:
        """Add an ``entity`` column to a C1 long frame by resolving each (symbol, date)."""
        return panel_frame.assign(entity=self.resolve_many(id_type, panel_frame["symbol"], panel_frame["date"]))
