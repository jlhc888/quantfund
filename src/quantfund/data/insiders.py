"""Insider transactions from Form 4 (SPEC-09 §09.7) and the ``insider_net_buy`` score.

Mechanism: an open-market PURCHASE (code P) is a costly signal of private information — the insider puts
their own cash at risk. Awards (A), option exercises (M), tax withholding (F) and gifts are compensation
mechanics with no signal, and sales are mostly diversification/liquidity. Trades under a pre-scheduled
Rule 10b5-1 plan are excluded: their timing was fixed in advance.

Timing: a Form 4 is knowable from its EDGAR ACCEPTANCE, never from the transaction or signature date
(that is the ~2-day look-ahead in many trackers). Amendments (4/A) are new rows, never overwrites.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from quantfund.core.calendar import close_time_utc
from quantfund.data.adapters.sec import filing_available_at
from quantfund.data.facts import FactTable

PLAN_RE = re.compile(r"10b5[\s\-–]*1", re.I)
TX_COLUMNS = ["entity", "owner", "code", "acquired", "shares", "price", "raw_price", "repaired", "value", "date",
              "plan", "doc_id", "doc_time", "available_at"]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find(el, path: str):
    """Namespace-agnostic child lookup by a '/'-separated local-name path; returns the text of <value> if any."""
    cur = el
    for part in path.split("/"):
        cur = next((c for c in list(cur) if _local(c.tag) == part), None) if cur is not None else None
    if cur is None:
        return None
    v = next((c for c in list(cur) if _local(c.tag) == "value"), None)
    return (v.text if v is not None else cur.text or "").strip() or None


def parse_form4(xml: bytes | str, accession: str, acceptance: pd.Timestamp | None, filing_date=None,
                cik_to_entity: Mapping[str, str] | Callable[[str], str | None] | None = None,
                day_range: Callable[[str, pd.Timestamp], tuple[float, float] | None] | None = None) -> pd.DataFrame:
    """Non-derivative transactions of one Form 4 (one row each). ``day_range(entity, date)`` -> (low, high) enables
    the price repair: when a reported price lies outside the day's range but price/shares lies inside it, the
    vendor put the total value in the price field; the repaired price is used and the raw one kept."""
    root = ET.fromstring(xml)
    issuer_cik = str(int(_find(root, "issuer/issuerCik") or 0))
    ent = (cik_to_entity(issuer_cik) if callable(cik_to_entity) else (cik_to_entity or {}).get(issuer_cik)) \
        if cik_to_entity is not None else issuer_cik
    owner_el = next((c for c in root.iter() if _local(c.tag) == "rptOwnerCik"), None)
    owner = str(int(owner_el.text)) if owner_el is not None and owner_el.text else "?"
    doc_plan = (_find(root, "aff10b5One") or "").lower() in ("1", "true")
    notes = {f.get("id"): (f.text or "") for f in root.iter() if _local(f.tag) == "footnote"}
    av = filing_available_at(acceptance, filing_date)
    rows = []
    for tx in (e for e in root.iter() if _local(e.tag) == "nonDerivativeTransaction"):
        code = _find(tx, "transactionCoding/transactionCode")
        shares = float(_find(tx, "transactionAmounts/transactionShares") or 0)
        price = _find(tx, "transactionAmounts/transactionPricePerShare")
        price = float(price) if price else np.nan
        ad = _find(tx, "transactionAmounts/transactionAcquiredDisposedCode") or ""
        date = pd.Timestamp(_find(tx, "transactionDate"))
        refs = [f.get("id") for f in tx.iter() if _local(f.tag) == "footnoteId"]
        plan = doc_plan or any(PLAN_RE.search(notes.get(r, "")) for r in refs)
        raw_price, repaired = price, False
        if day_range is not None and shares > 0 and np.isfinite(price):
            rng = day_range(ent, date)
            if rng is not None:
                lo, hi = rng
                if not lo <= price <= hi and lo <= price / shares <= hi:
                    price, repaired = price / shares, True
        rows.append({"entity": ent, "owner": owner, "code": code, "acquired": ad == "A", "shares": shares,
                     "price": price, "raw_price": raw_price, "repaired": repaired,
                     "value": shares * price if np.isfinite(price) else np.nan, "date": date, "plan": bool(plan),
                     "doc_id": accession, "doc_time": acceptance if acceptance is not None else pd.NaT,
                     "available_at": av})
    return pd.DataFrame(rows, columns=TX_COLUMNS)


def to_facts(tx: pd.DataFrame) -> FactTable:
    """Store transactions in contract C5: field form4:shares (signed), dims identify owner/code/plan/row."""
    if tx.empty:
        return FactTable.empty()
    d = tx.reset_index(drop=True)
    sign = np.where(d["acquired"], 1.0, -1.0)
    return FactTable(pd.DataFrame({
        "entity": d["entity"], "field": "form4:shares", "period_start": d["date"], "period_end": d["date"],
        "value": d["shares"] * sign, "unit": "shares",
        "dims": [f"owner={o};code={c};plan={int(p)};px={px:.6g};i={i}"
                 for i, (o, c, p, px) in enumerate(zip(d["owner"], d["code"], d["plan"], d["price"], strict=True))],
        "source": "sec", "doc_id": d["doc_id"], "source_rank": 0, "event_time": pd.to_datetime(d["date"], utc=True),
        "available_at": d["available_at"], "doc_time": d["doc_time"], "raw_value": d["shares"] * sign,
        "repaired": d["repaired"]}))


def _intervals_to_grid(starts: np.ndarray, ends: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
    acc = np.zeros(n + 1)
    np.add.at(acc, np.clip(starts, 0, n), weights)
    np.add.at(acc, np.clip(ends, 0, n), -weights)
    return np.cumsum(acc)[:n]


def insider_buying(tx: pd.DataFrame, dates, window_days: int = 90, decision_time=close_time_utc
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(distinct open-market buyers, purchase dollars) per date × entity over the trailing window, counting a
    trade only from the first decision time at or after its acceptance. Code P, acquired, not under a 10b5-1
    plan. Amendments: the latest-known copy of (entity, owner, date, shares) is counted once."""
    dates = pd.DatetimeIndex(dates)
    dt = pd.DatetimeIndex([decision_time(d) for d in dates]).as_unit("ns")
    b = tx[(tx["code"] == "P") & tx["acquired"] & ~tx["plan"]].copy()
    ents = sorted(tx["entity"].dropna().unique())
    buyers = pd.DataFrame(0.0, index=dates, columns=ents)
    dollars = pd.DataFrame(0.0, index=dates, columns=ents)
    if b.empty:
        return buyers, dollars
    b = b.sort_values("available_at").drop_duplicates(["entity", "owner", "date", "shares"], keep="first")
    b["s"] = dt.searchsorted(pd.DatetimeIndex(pd.to_datetime(b["available_at"], utc=True)).as_unit("ns"))  # first decision at/after acceptance
    b["e"] = dates.as_unit("ns").searchsorted(
        pd.DatetimeIndex(b["date"] + pd.Timedelta(days=window_days)).as_unit("ns"), side="right")
    b = b[b["e"] > b["s"]]
    n = len(dates)
    for ent, g in b.groupby("entity"):
        dollars[ent] = _intervals_to_grid(g["s"].to_numpy(), g["e"].to_numpy(), g["value"].fillna(0).to_numpy(), n)
        cnt = np.zeros(n)
        for _, go in g.groupby("owner"):  # union of one owner's windows counts once
            cov = _intervals_to_grid(go["s"].to_numpy(), go["e"].to_numpy(), np.ones(len(go)), n)
            cnt += cov > 0
        buyers[ent] = cnt
    return buyers, dollars
