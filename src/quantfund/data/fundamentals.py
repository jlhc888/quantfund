"""Fundamentals from XBRL (SPEC-09 §09.6): companyfacts -> FactTable, standalone quarters, TTM.

Timing is everything. Every fact carries the accession of the filing that reported it, ``available_at`` from
that filing's EDGAR acceptance (§09.5), and the original value is never overwritten by a later restatement
(10-K/A, or the restated comparative in next year's 10-K). Q4 is never reported on its own: it is DERIVED as
FY − 9M (and Q2/Q3 from year-to-date cash-flow figures) — and only inside an ``as_of(t)`` snapshot, so a derived
quarter exists only once both of its inputs were public.

Counter-example avoided: OpenBB's ``_dedup_latest_filed`` keeps the latest restated value for every period,
which back-fills history with numbers nobody had at the time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from quantfund.core.calendar import close_time_utc
from quantfund.data.adapters.sec import filing_available_at
from quantfund.data.facts import FactTable

log = logging.getLogger(__name__)

# canonical field -> XBRL concepts in priority order (a small, curated map; anything else is logged, not guessed)
CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": ("us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
                "us-gaap:SalesRevenueNet", "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax"),
    "gross_profit": ("us-gaap:GrossProfit",),
    "operating_income": ("us-gaap:OperatingIncomeLoss",),
    "net_income": ("us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss"),
    "cfo": ("us-gaap:NetCashProvidedByUsedInOperatingActivities",),
    "assets": ("us-gaap:Assets",),
    "liabilities": ("us-gaap:Liabilities",),
    "equity": ("us-gaap:StockholdersEquity",
               "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "shares_out": ("dei:EntityCommonStockSharesOutstanding", "us-gaap:CommonStockSharesOutstanding"),
}
FLOWS = ("revenue", "gross_profit", "operating_income", "net_income", "cfo")
RANK_0 = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A", "40-F", "40-F/A", "10-KT", "10-QT"}
PARSER_VERSION = 1


def _rank(form: str) -> int:
    return 0 if form in RANK_0 else (1 if form.startswith("8-K") else 2)


def facts_from_companyfacts(raw: dict, cik_to_entity: Mapping[str, str] | Callable[[str], str | None],
                            acceptance: Mapping[str, pd.Timestamp | None] | None = None,
                            concepts: dict[str, tuple[str, ...]] = CONCEPTS) -> tuple[FactTable, list[str]]:
    """companyfacts JSON -> FactTable (field ``fund:<canonical>``, doc_id = accession). ``acceptance`` maps
    accession -> EDGAR acceptance time (from the submissions feed); when missing, the filing date rule applies.
    Returns (facts, unmapped concept names)."""
    cik = str(int(raw.get("cik", 0)))
    entity = cik_to_entity(cik) if callable(cik_to_entity) else cik_to_entity.get(cik)
    if entity is None:
        return FactTable.empty(), []
    acceptance = acceptance or {}
    prio = {c: (canon, i) for canon, cs in concepts.items() for i, c in enumerate(cs)}
    rows, unmapped = [], []
    for ns, block in raw.get("facts", {}).items():
        for concept, body in block.items():
            name = f"{ns}:{concept}"
            if name not in prio:
                unmapped.append(name)
                continue
            canon, p = prio[name]
            for unit, entries in body.get("units", {}).items():
                for e in entries:
                    acc = e.get("accn")
                    if not acc or e.get("val") is None:
                        continue
                    acc_t = acceptance.get(acc)
                    rows.append({
                        "entity": entity, "field": f"fund:{canon}", "_prio": p,
                        "period_start": pd.Timestamp(e["start"]) if e.get("start") else pd.NaT,
                        "period_end": pd.Timestamp(e["end"]), "value": float(e["val"]), "unit": unit, "dims": "",
                        "source": "sec", "doc_id": acc, "source_rank": _rank(e.get("form", "")),
                        "doc_time": acc_t if acc_t is not None else pd.NaT,
                        "available_at": filing_available_at(acc_t, e.get("filed")),
                        "parser_version": PARSER_VERSION,
                    })
    if unmapped:
        log.info("companyfacts CIK %s: %d unmapped concepts (e.g. %s)", cik, len(unmapped), unmapped[:3])
    if not rows:
        return FactTable.empty(), unmapped
    df = pd.DataFrame(rows).sort_values("_prio")
    df = df.drop_duplicates(["entity", "field", "period_start", "period_end", "dims", "doc_id"], keep="first")
    return FactTable(df.drop(columns="_prio")), unmapped


# ---------------------------------------------------------------- derived quarters (inside an as_of snapshot)
def _days(a, b) -> float:
    return (pd.Timestamp(b) - pd.Timestamp(a)).days


def standalone_quarters(ft: FactTable, t, field: str, entity: str | None = None) -> pd.DataFrame:
    """Quarterly (≈3-month) values per entity known at t: reported quarters, plus quarters derived from
    year-to-date figures sharing a fiscal-year start (Q4 = FY − 9M, Q3 = 9M − 6M, ...). A derived quarter
    exists only if both inputs are in the as_of(t) snapshot. Columns: entity, period_start, period_end, value,
    derived."""
    L = ft.latest(t, field)
    if entity is not None:
        L = L[L["entity"] == entity]
    L = L[L["period_start"].notna()]
    out = []
    for ent, g in L.groupby("entity"):
        dur = (g["period_end"] - g["period_start"]).dt.days
        q = {r.period_end: (r.period_start, r.value, False) for r in g[(dur >= 80) & (dur <= 100)].itertuples()}
        for s, ytd in g[(dur > 100) & (dur <= 380)].groupby("period_start"):
            ytd = ytd.sort_values("period_end")
            # chain: each YTD minus the previous YTD (or the reported first quarter) of the same fiscal year
            prev_end, prev_val = None, None
            first_q = [(e, v) for e, (st, v, _) in q.items() if st == s]
            if first_q:
                prev_end, prev_val = min(first_q)
            for r in ytd.itertuples():
                if prev_end is not None and 80 <= _days(prev_end, r.period_end) <= 100 and r.period_end not in q:
                    q[r.period_end] = (prev_end + pd.Timedelta(days=1), r.value - prev_val, True)
                prev_end, prev_val = r.period_end, r.value
        # FY with only three-month 10-Q figures (no 9M YTD): Q4 = FY − (Q1 + Q2 + Q3)
        for r in g[(dur >= 350) & (dur <= 380)].itertuples():
            if r.period_end in q:
                continue
            inside = sorted((e, v) for e, (st, v, _) in q.items() if r.period_start <= st and e < r.period_end)
            if len(inside) == 3 and 80 <= _days(inside[-1][0], r.period_end) <= 100:
                q[r.period_end] = (inside[-1][0] + pd.Timedelta(days=1), r.value - sum(v for _, v in inside), True)
        for e, (st, v, d) in q.items():
            out.append((ent, st, e, v, d))
    return pd.DataFrame(out, columns=["entity", "period_start", "period_end", "value", "derived"]).sort_values(
        ["entity", "period_end"]).reset_index(drop=True)


def _ttm_from_quarters(qs: pd.DataFrame) -> tuple[float, pd.Timestamp | None]:
    qs = qs.sort_values("period_end")
    if len(qs) < 4:
        return np.nan, None
    last4 = qs.iloc[-4:]
    gaps = np.diff(last4["period_end"].to_numpy()).astype("timedelta64[D]").astype(int)
    if not ((gaps >= 80) & (gaps <= 100)).all():
        return np.nan, None
    return float(last4["value"].sum()), last4["period_end"].iloc[-1]


def ttm(ft: FactTable, field: str, dates, staleness_limit=pd.Timedelta("400D"),
        decision_time=close_time_utc) -> pd.DataFrame:
    """date × entity trailing-twelve-month sum of the last four consecutive standalone quarters known at the
    decision time of each date. Recomputed only at knowledge change points (each new filing)."""
    dates = pd.DatetimeIndex(dates)
    d = ft.df[ft.df["field"] == field]
    ents = sorted(d["entity"].unique())
    out = pd.DataFrame(np.nan, index=dates, columns=ents)
    if d.empty:
        return out
    dt = pd.DatetimeIndex([decision_time(x) for x in dates])
    for ent in ents:
        ge = d[d["entity"] == ent]
        sub = FactTable.__new__(FactTable)
        sub.df = ge
        pts = []
        for at in sorted(ge["available_at"].unique()):
            v, end = _ttm_from_quarters(standalone_quarters(sub, at, field, ent))
            pts.append((pd.Timestamp(at), v, end))
        tl = pd.DataFrame(pts, columns=["at", "v", "end"])
        idx = tl["at"].searchsorted(dt, side="right") - 1
        vals = np.where(idx >= 0, tl["v"].to_numpy()[np.clip(idx, 0, None)], np.nan)
        end_arr = pd.to_datetime(tl["end"]).to_numpy(dtype="datetime64[ns]")
        ends = pd.DatetimeIndex(np.where(idx >= 0, end_arr[np.clip(idx, 0, None)], np.datetime64("NaT", "ns")))
        fresh = (dates - ends) <= staleness_limit
        out[ent] = np.where(fresh, vals, np.nan)
    return out


def latest_instant(ft: FactTable, field: str, dates, staleness_limit=pd.Timedelta("400D")) -> pd.DataFrame:
    """date × entity latest balance-sheet value (most recent period_end known at each decision time)."""
    sub = FactTable.__new__(FactTable)
    sub.df = ft.df[(ft.df["field"] == field) & ft.df["period_start"].isna()]
    return sub.to_wide(field, dates, staleness_limit)
