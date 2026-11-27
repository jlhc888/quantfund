"""Panel — contract C1 (SPEC-01 §01.1).

Long format, one row per (date, symbol), with RAW OHLC, ``adj_factor`` and ``available_at`` (knowledge time).
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd

REQUIRED = ["date", "symbol", "open", "high", "low", "close", "volume", "adj_factor", "available_at"]
PRICE_FIELDS = ("open", "high", "low", "close")


class Panel:
    def __init__(self, df: pd.DataFrame):
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            raise ValueError(f"Panel missing required columns: {missing}")
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["available_at"] = pd.to_datetime(df["available_at"], utc=True)
        df["symbol"] = df["symbol"].astype(str)
        if df.duplicated(["date", "symbol"]).any():
            raise ValueError("Panel has duplicate (date, symbol) rows")
        df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
        if "adj_close" not in df.columns:
            df["adj_close"] = df["close"] * df["adj_factor"]
        self._df = df

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_wide(
        cls,
        fields: dict[str, pd.DataFrame],
        available_at: pd.DataFrame | None = None,
        available_lag: pd.Timedelta = pd.Timedelta(hours=20, minutes=15),
    ) -> Panel:
        """Build from wide frames. ``available_at`` defaults to date + lag (UTC; ~16:15 NY)."""
        parts = {k: v.stack(future_stack=True).rename(k) for k, v in fields.items()}
        df = pd.concat(parts.values(), axis=1).reset_index()
        df.columns = ["date", "symbol", *parts.keys()]
        df = df.dropna(subset=["close"])
        if "adj_factor" not in df:
            df["adj_factor"] = 1.0
        if available_at is None:
            df["available_at"] = (pd.to_datetime(df["date"]) + available_lag).dt.tz_localize("UTC")
        else:
            df["available_at"] = available_at.stack().reindex(pd.MultiIndex.from_frame(df[["date", "symbol"]])).values
        return cls(df)

    # ------------------------------------------------------------------ views
    @property
    def frame(self) -> pd.DataFrame:
        return self._df

    @cached_property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self._df["date"].unique()))

    @cached_property
    def symbols(self) -> list[str]:
        return sorted(self._df["symbol"].unique())

    def field(self, name: str, adjusted: bool = False) -> pd.DataFrame:
        """Wide date×symbol view. ``adjusted=True`` multiplies prices by ``adj_factor``."""
        if name == "adj_close":
            name, adjusted = "close", True
        wide = self._df.pivot(index="date", columns="symbol", values=name).sort_index()
        wide = wide.reindex(columns=self.symbols)
        if adjusted and name in PRICE_FIELDS:
            fac = self._df.pivot(index="date", columns="symbol", values="adj_factor").reindex(columns=self.symbols)
            wide = wide * fac
        wide.columns.name = None
        return wide

    def ohlcv(self, adjusted: bool = True) -> dict[str, pd.DataFrame]:
        out = {f: self.field(f, adjusted=adjusted) for f in PRICE_FIELDS}
        out["volume"] = self.field("volume")
        return out

    def dollar_volume(self) -> pd.DataFrame:
        return self.field("close") * self.field("volume")

    def _carry(self, new: Panel, t: pd.Timestamp | None = None) -> Panel:
        """Views keep the point-in-time companions (SPEC-09): the security master and the reference data (cut to
        what was known at ``t`` when given). Ground truth used by tests (``truth``, ``regimes``) is not carried."""
        if getattr(self, "secmaster", None) is not None:
            new.secmaster = self.secmaster
        ref = getattr(self, "reference", None)
        if ref is not None:
            new.reference = ref.as_of(t) if t is not None else ref
        facts = getattr(self, "facts", None)
        if facts is not None:
            new.facts = facts.as_of(t) if t is not None else facts
        dl = getattr(self, "delistings", None)
        if dl is not None:  # a delisting is known only after its last bar (SPEC-17 §17.1)
            new.delistings = dl[dl["last_date"] < t.tz_convert(None).normalize()] if t is not None else dl
        return new

    def as_of(self, t: pd.Timestamp | str) -> Panel:
        """Only rows knowable at time ``t`` (AC-01.1.2)."""
        t = pd.Timestamp(t)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        return self._carry(Panel(self._df[self._df["available_at"] <= t]), t)

    def between(self, start=None, end=None) -> Panel:
        d = self._df
        if start is not None:
            d = d[d["date"] >= pd.Timestamp(start)]
        if end is not None:
            d = d[d["date"] <= pd.Timestamp(end)]
        return self._carry(Panel(d))

    def __len__(self) -> int:
        return len(self._df)

    def __repr__(self) -> str:
        if len(self) == 0:
            return "Panel(empty)"
        return f"Panel({len(self.symbols)} symbols, {self.dates[0].date()}→{self.dates[-1].date()}, {len(self)} rows)"


def log_returns_wide(px: pd.DataFrame) -> pd.DataFrame:
    return np.log(px / px.shift(1))
