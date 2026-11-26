"""13F holdings (SPEC-09 §09.8) -> ownership breadth and crowding.

Mechanism: positions are ≥ 45 days stale when they become public, so this is NOT a copy-trading signal. What
persists: (1) changes in ownership BREADTH (Chen-Hong-Stein 2002: falling breadth = binding short-sale
constraints = overpricing, so rising breadth is bullish); (2) CROWDING — overlap across managers' books, which
raises the risk of deleveraging cascades; a risk input (SPEC-10 attribution / risk report), not alpha.

Timing: knowable at the filing's EDGAR acceptance, never at the quarter end it describes. Key per position:
(filer_cik, cusip, put_call, sh_prn) — an option row is not the share row. Units: before 2023 the value column
was reported in $ thousands; if a filing's median implied price is below $1 it is treated as thousands, fixed and
flagged.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from quantfund.core.calendar import close_time_utc
from quantfund.data.adapters.sec import filing_available_at

H_COLUMNS = ["filer", "cusip", "put_call", "sh_prn", "shares", "value", "units_fixed", "period_end", "doc_id",
             "available_at"]


def _local(t):
    return t.rsplit("}", 1)[-1]


def _child(el, name):
    for c in el.iter():
        if _local(c.tag) == name:
            return (c.text or "").strip()
    return ""


def parse_13f_table(xml: bytes | str, filer_cik: str, accession: str, period_end, acceptance=None,
                    filing_date=None) -> pd.DataFrame:
    root = ET.fromstring(xml)
    rows = []
    for it in (e for e in root.iter() if _local(e.tag) == "infoTable"):
        rows.append({"cusip": _child(it, "cusip").upper(), "put_call": _child(it, "putCall").upper(),
                     "sh_prn": _child(it, "sshPrnamtType").upper() or "SH",
                     "shares": float(_child(it, "sshPrnamt") or 0), "value": float(_child(it, "value") or 0)})
    df = pd.DataFrame(rows, columns=["cusip", "put_call", "sh_prn", "shares", "value"])
    if df.empty:
        return pd.DataFrame(columns=H_COLUMNS)
    df = df.groupby(["cusip", "put_call", "sh_prn"], as_index=False)[["shares", "value"]].sum()
    sh = df[(df["sh_prn"] == "SH") & (df["put_call"] == "") & (df["shares"] > 0)]
    fixed = bool(len(sh) and float((sh["value"] / sh["shares"]).median()) < 1.0)
    if fixed:
        df["value"] = df["value"] * 1000.0
    df["units_fixed"] = fixed
    df["filer"] = str(int(filer_cik))
    df["period_end"] = pd.Timestamp(period_end)
    df["doc_id"] = accession
    df["available_at"] = filing_available_at(acceptance, filing_date)
    return df[H_COLUMNS]


def _snapshots(h: pd.DataFrame, dates, decision_time):
    """Yield (date index from which it applies, filer -> holdings frame) at each filing's knowledge time; a later
    filing for the same filer (or an amendment) replaces that filer's book from its own acceptance onward."""
    dates = pd.DatetimeIndex(dates)
    dt = pd.DatetimeIndex([decision_time(d) for d in dates]).as_unit("ns")
    h = h.sort_values(["available_at", "doc_id"])
    for at, g in h.groupby("available_at", sort=True):
        yield int(dt.searchsorted(pd.Timestamp(at).as_unit("ns"))), g


def breadth_and_crowding(h: pd.DataFrame, cusip_to_entity, dates, decision_time=close_time_utc
                         ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Per date × entity: breadth = share of active filers holding the stock long (SH, no put/call);
    crowding = Σ over filers of the stock's weight in that filer's 13F book. Also the active-filer count.
    Each filer's most recent filing known at the decision time is its current book."""
    dates = pd.DatetimeIndex(dates)
    h = h[(h["sh_prn"] == "SH") & (h["put_call"] == "") & (h["shares"] > 0)].copy()
    ents = h["cusip"].map(cusip_to_entity) if callable(cusip_to_entity) else h["cusip"].map(dict(cusip_to_entity))
    h["entity"] = ents
    h = h.dropna(subset=["entity"])
    cols = sorted(h["entity"].unique())
    n = len(dates)
    breadth = np.zeros((n, len(cols)))
    crowd = np.zeros((n, len(cols)))
    active = np.zeros(n)
    ci = {c: i for i, c in enumerate(cols)}
    books: dict[str, tuple[pd.Timestamp, np.ndarray, np.ndarray]] = {}  # filer -> (period_end, holds, weights)
    events = list(_snapshots(h, dates, decision_time))
    cur_b, cur_c = np.zeros(len(cols)), np.zeros(len(cols))
    k = 0
    for i in range(n):
        while k < len(events) and events[k][0] <= i:
            for filer, g in events[k][1].groupby("filer"):
                pe = g["period_end"].iloc[0]
                old = books.get(filer)
                if old is not None and old[0] > pe:
                    continue  # a late copy of an older quarter never replaces a newer book
                holds = np.zeros(len(cols))
                w = np.zeros(len(cols))
                idx = g["entity"].map(ci).to_numpy()
                holds[idx] = 1.0
                tot = g["value"].sum()
                np.add.at(w, idx, (g["value"] / tot).to_numpy() if tot > 0 else 0.0)
                if old is not None:
                    cur_b -= old[1]
                    cur_c -= old[2]
                cur_b += holds
                cur_c += w
                books[filer] = (pe, holds, w)
            k += 1
        active[i] = len(books)
        breadth[i] = cur_b / max(len(books), 1)
        crowd[i] = cur_c
    return (pd.DataFrame(breadth, index=dates, columns=cols), pd.DataFrame(crowd, index=dates, columns=cols),
            pd.Series(active, index=dates))
