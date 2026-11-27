"""Security master v2 for real data (SPEC-17 §17.1).

Where each identifier comes from:
  * EDGAR gives the permanent entity id (CIK), former names with dates, the filing history (first and last filing,
    deregistration forms) and TODAY's tickers. It has no ticker history.
  * Ticker history therefore comes from the price vendor's securities table, the only source that knows a dead
    company's ticker and which later company reused it.
EDGAR is used to cross-check the vendor: today's ticker -> CIK must agree with the vendor's live row. A
disagreement is reported, never silently resolved. When EDGAR is the only source of a ticker, its interval starts
conservatively (after the last name change): history is dropped rather than attached to the wrong company.

Vendor securities table (``securities.csv``), one row per vendor symbol:
    symbol        permanent vendor symbol, also the price file name and the panel symbol (id_type "ticker")
    exch_ticker   exchange ticker it traded under (optional; default: symbol)
    cik           SEC CIK (optional)
    name, first_date, last_date (blank while listed), delist_reason, delist_return (optional)
Optional ``ticker_history.csv`` (symbol, exch_ticker, valid_from, valid_to) overrides exch_ticker for symbols that
changed ticker during their life.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantfund.data.secmaster import COLUMNS, SecurityMaster, overlap_issues

DEREGISTRATION_FORMS = ("25", "25-NSE", "15-12B", "15-12G", "15-15D")


def entity_for(cik, symbol: str) -> str:
    if cik is not None and str(cik).strip() not in ("", "nan", "None"):
        return f"CIK{int(float(cik)):010d}"
    return f"V:{symbol}"


def _end(last_date) -> pd.Timestamp | None:
    """valid_to is exclusive: the day after the last bar (None while listed)."""
    if last_date is None or (isinstance(last_date, float) and np.isnan(last_date)) or str(last_date).strip() == "":
        return None
    return pd.Timestamp(last_date).normalize() + pd.Timedelta(days=1)


def load_securities(directory: str | Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    d = Path(directory)
    sec = pd.read_csv(d / "securities.csv", dtype={"symbol": str, "exch_ticker": str, "cik": str})
    need = {"symbol", "first_date"}
    if missing := need - set(sec.columns):
        raise ValueError(f"securities.csv missing columns {sorted(missing)}")
    if sec["symbol"].duplicated().any():
        raise ValueError(f"securities.csv: duplicate symbols {sorted(sec.loc[sec['symbol'].duplicated(), 'symbol'])[:5]}")
    hist = pd.read_csv(d / "ticker_history.csv", dtype=str) if (d / "ticker_history.csv").exists() else None
    return sec, hist


def from_vendor(sec: pd.DataFrame, hist: pd.DataFrame | None = None, source: str = "vendor") -> pd.DataFrame:
    rows = []
    hist_by = {s: g for s, g in hist.groupby("symbol")} if hist is not None else {}
    for r in sec.itertuples(index=False):
        sym = str(r.symbol)
        cik = getattr(r, "cik", None)
        ent = entity_for(cik, sym)
        a, b = pd.Timestamp(r.first_date).normalize(), _end(getattr(r, "last_date", None))
        rows.append((ent, "ticker", sym, a, b, source))
        if ent.startswith("CIK"):
            rows.append((ent, "cik", str(int(float(cik))), a, b, source))
        if sym in hist_by:
            for h in hist_by[sym].itertuples(index=False):
                rows.append((ent, "exch_ticker", str(h.exch_ticker).upper(), pd.Timestamp(h.valid_from).normalize(),
                             _end_excl(h.valid_to), source))
        else:
            et = getattr(r, "exch_ticker", None)
            et = sym if et is None or str(et) in ("", "nan") else str(et)
            rows.append((ent, "exch_ticker", et.upper(), a, b, source))
    df = pd.DataFrame(rows, columns=COLUMNS)
    # one CIK may have several vendor symbols (share classes) over overlapping dates: keep one cik row per span
    return _coalesce(df)


def _end_excl(v) -> pd.Timestamp | None:
    return None if v is None or str(v).strip() in ("", "nan") else pd.Timestamp(v).normalize()


def _coalesce(df: pd.DataFrame) -> pd.DataFrame:
    """Merge overlapping or touching intervals of the same (entity, id_type, id_value)."""
    out = []
    big = pd.Timestamp.max.normalize()
    for (ent, t, v), g in df.groupby(["entity", "id_type", "id_value"], sort=False):
        g = g.assign(e=g["valid_to"].fillna(big)).sort_values("valid_from")
        cur_a, cur_b, src = None, None, None
        for r in g.itertuples(index=False):
            if cur_a is None:
                cur_a, cur_b, src = r.valid_from, r.e, r.source
            elif r.valid_from <= cur_b:
                cur_b = max(cur_b, r.e)
            else:
                out.append((ent, t, v, cur_a, None if cur_b == big else cur_b, src))
                cur_a, cur_b, src = r.valid_from, r.e, r.source
        out.append((ent, t, v, cur_a, None if cur_b == big else cur_b, src))
    return pd.DataFrame(out, columns=COLUMNS)


def edgar_company(submissions: dict) -> dict:
    """Facts EDGAR knows about one CIK: first/last filing, deregistration, former names, current tickers."""
    r = submissions.get("filings", {}).get("recent", {})
    dates = pd.to_datetime(pd.Series(r.get("filingDate", []), dtype=object), errors="coerce").dropna()
    forms = pd.Series(r.get("form", []), dtype=object)
    fdates = pd.to_datetime(pd.Series(r.get("filingDate", []), dtype=object), errors="coerce")
    dereg = fdates[forms.isin(DEREGISTRATION_FORMS).to_numpy()] if len(forms) else pd.Series(dtype="datetime64[ns]")
    former = [(f.get("name"), pd.to_datetime(f.get("from"), errors="coerce"), pd.to_datetime(f.get("to"), errors="coerce"))
              for f in submissions.get("formerNames", []) or []]
    last_rename = max((t for _, _, t in former if pd.notna(t)), default=None)
    return {"cik": str(int(submissions.get("cik", 0))), "name": submissions.get("name", ""),
            "tickers": [str(t).upper() for t in submissions.get("tickers", []) or []],
            "first_filing": dates.min() if len(dates) else None, "last_filing": dates.max() if len(dates) else None,
            "deregistered": dereg.max() if len(dereg) else None, "former_names": former,
            "last_rename": last_rename.tz_localize(None).normalize() if last_rename is not None else None}


def from_edgar(company_tickers: dict, submissions: dict[str, dict] | None = None, today=None) -> pd.DataFrame:
    """Rows from EDGAR ``company_tickers.json`` ({"0": {"cik_str", "ticker", "title"}, ...}) and, when given, each
    CIK's submissions. Today's ticker is valid from the later of the first filing and the last name change (a
    conservative start: earlier history is not attached), source ``edgar_current``."""
    today = pd.Timestamp(today or pd.Timestamp.now(tz="UTC").date()).normalize()
    subs = submissions or {}
    rows = []
    for v in company_tickers.values():
        cik = str(int(v["cik_str"]))
        ent = entity_for(cik, "")
        info = edgar_company(subs[cik]) if cik in subs else {}
        start = info.get("first_filing")
        if info.get("last_rename") is not None:
            start = max(x for x in (start, info["last_rename"]) if x is not None)
        start = pd.Timestamp(start).normalize() if start is not None else today
        rows.append((ent, "cik", cik, info.get("first_filing") or start, None, "edgar"))
        rows.append((ent, "exch_ticker", str(v["ticker"]).upper(), min(start, today), None, "edgar_current"))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["valid_from"] = pd.to_datetime(df["valid_from"]).dt.tz_localize(None).dt.normalize()
    return _coalesce(df)


def assemble(vendor: pd.DataFrame, edgar: pd.DataFrame | None = None, today=None
          ) -> tuple[SecurityMaster, list[tuple[str, str]]]:
    """Vendor rows win; EDGAR adds identifiers for entities the vendor does not cover and cross-checks today's
    tickers. Returns the master and a list of (kind, detail) issues."""
    today = pd.Timestamp(today or pd.Timestamp.now(tz="UTC").date()).normalize()
    issues: list[tuple[str, str]] = []
    rows = [vendor]
    if edgar is not None and len(edgar):
        sm_v = SecurityMaster(vendor)
        keep = []
        for r in edgar.itertuples(index=False):
            if r.id_type == "exch_ticker":
                held = sm_v.resolve("exch_ticker", r.id_value, today)
                if held is not None:
                    if held != r.entity:
                        issues.append(("ticker_conflict", f"{r.id_value}: vendor says {held}, EDGAR says {r.entity}"))
                    continue  # the vendor row already covers today
                # drop the EDGAR interval where it would overlap a vendor interval for the same ticker
                vt = vendor[(vendor["id_type"] == "exch_ticker") & (vendor["id_value"] == r.id_value)]
                last_end = vt["valid_to"].dropna().max() if len(vt) else None
                start = max(r.valid_from, last_end) if last_end is not None and pd.notna(last_end) else r.valid_from
                if vt["valid_to"].isna().any():
                    issues.append(("ticker_conflict", f"{r.id_value}: open vendor row and EDGAR row"))
                    continue
                keep.append(r._replace(valid_from=start))
            elif r.id_type == "cik":
                if ((vendor["id_type"] == "cik") & (vendor["id_value"] == r.id_value)).any():
                    continue
                keep.append(r)
        if keep:
            rows.append(pd.DataFrame(keep, columns=COLUMNS))
    df = pd.concat(rows, ignore_index=True)
    bad = overlap_issues(df)
    if bad:
        issues += bad
        raise ValueError("security master overlaps: " + "; ".join(d for _, d in bad[:5]))
    return SecurityMaster(df), issues


def delistings(sec: pd.DataFrame) -> pd.DataFrame:
    """Per vendor symbol: last date, reason and delisting return (NaN when the vendor gives none)."""
    d = sec[sec.get("last_date", pd.Series(dtype=object)).notna()].copy() if "last_date" in sec else sec.iloc[:0].copy()
    d = d[d["last_date"].astype(str).str.strip() != ""]
    out = pd.DataFrame({"symbol": d["symbol"].astype(str), "last_date": pd.to_datetime(d["last_date"]),
                        "reason": d["delist_reason"] if "delist_reason" in d else "",
                        "delist_return": pd.to_numeric(d["delist_return"], errors="coerce") if "delist_return" in d
                        else np.nan})
    return out.set_index("symbol")
