"""Financial Modeling Prep, stable API (SPEC-18 §18.2). Base ``https://financialmodelingprep.com/stable``; key in
the ``apikey`` header (``QF_FMP_KEY``).

Endpoints and fields as documented on FMP's stable-API pages (read 2026-11-27):
  historical-price-eod/full            symbol, date, open, high, low, close, volume, change, changePercent, vwap
  historical-price-eod/dividend-adjusted  symbol, date, adjOpen, adjHigh, adjLow, adjClose, volume
  splits                               symbol, date, numerator, denominator, splitType
  dividends                            symbol, date, recordDate, paymentDate, declarationDate, adjDividend, dividend
  delisted-companies                   symbol, companyName, exchange, ipoDate, delistedDate   (≤ 100 per page)
  symbol-change                        date, companyName, oldSymbol, newSymbol
  profile                              symbol, cik, isin, cusip, exchange, sector, industry, ipoDate, isActivelyTrading…
  income-statement (and balance-sheet-statement, cash-flow-statement)
                                       date, symbol, cik, filingDate, acceptedDate, fiscalYear, period, <line items>
  insider-trading/search               symbol, filingDate, transactionDate, reportingCik, companyCik, transactionType,
                                       securitiesOwned, reportingName, typeOfOwner, acquisitionOrDisposition,
                                       directOrIndirect, formType, securitiesTransacted, price, securityName, url
  house-trades / senate-trades         symbol, disclosureDate, transactionDate, firstName, lastName, office, district,
                                       owner, assetDescription, assetType, type, amount, comment, link
FMP gives no Rule 10b5-1 flag on insider trades: rows carry ``plan_known = False`` (prefer EDGAR or Equibles for
the insider signal).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import SecretStr

from quantfund.data.adapters.base import Cut, Query, RawPayload, finish_ohlcv, register
from quantfund.data.adapters.sec import ET, filing_available_at
from quantfund.data.panel import Panel
from quantfund.data.providers.http import JSONClient
from quantfund.data.providers.prices import OHLCV, to_raw

BASE = "https://financialmodelingprep.com/stable"
KEY_ENV = "QF_FMP_KEY"
STATEMENT_FIELDS = {
    "income-statement": {"revenue": "revenue", "grossProfit": "gross_profit", "operatingIncome": "operating_income",
                         "netIncome": "net_income", "weightedAverageShsOut": "shares_out"},
    "balance-sheet-statement": {"totalAssets": "assets", "totalLiabilities": "liabilities",
                                "totalStockholdersEquity": "equity"},
    "cash-flow-statement": {"operatingCashFlow": "cfo"},
}
INSTANT = {"assets", "liabilities", "equity", "shares_out"}  # balance-sheet style: period_start = NaT


def client(**kw) -> JSONClient:
    return JSONClient("fmp", BASE, KEY_ENV, auth=lambda k: {"apikey": k}, **kw)


def _cik_entity(cik) -> str | None:
    try:
        return f"CIK{int(str(cik)):010d}" if cik not in (None, "") else None
    except ValueError:
        return None


# ------------------------------------------------------------------ pure parsers
def prices_frame(symbol: str, full: list[dict], divadj: list[dict], splits: list[dict]) -> tuple[pd.DataFrame, dict]:
    """C1 rows for one symbol: raw OHLCV rebuilt from the split-adjusted bars, adj_close from ``adjClose``."""
    f = pd.DataFrame(full)
    if f.empty:
        return pd.DataFrame(columns=OHLCV), {"rows": 0}
    f = f.assign(date=pd.to_datetime(f["date"]))[["date", "open", "high", "low", "close", "volume"]]
    d = pd.DataFrame(divadj)
    if not d.empty:
        d = d.assign(date=pd.to_datetime(d["date"]))[["date", "adjClose"]].rename(columns={"adjClose": "adj_close"})
        f = f.merge(d, on="date", how="left")
    else:
        f["adj_close"] = np.nan
    f["adj_close"] = f["adj_close"].fillna(f["close"])  # no dividend-adjusted bar: split-adjusted close
    sp = pd.DataFrame(splits)
    sp = (sp.assign(date=pd.to_datetime(sp["date"]), ratio=sp["numerator"] / sp["denominator"])[["date", "ratio"]]
          if not sp.empty else pd.DataFrame(columns=["date", "ratio"]))
    raw, adjusted = to_raw(f, sp)
    raw["symbol"] = symbol
    return raw[OHLCV], {"rows": len(raw), "splits": len(sp), "splits_not_adjusted": int((~adjusted).sum())}


def delisted_frame(rows: list[dict]) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=["symbol", "companyName", "exchange", "ipoDate", "delistedDate"])
    return d.assign(ipoDate=pd.to_datetime(d["ipoDate"], errors="coerce"),
                    delistedDate=pd.to_datetime(d["delistedDate"], errors="coerce"))


def symbol_changes_frame(rows: list[dict]) -> pd.DataFrame:
    d = pd.DataFrame(rows, columns=["date", "companyName", "oldSymbol", "newSymbol"])
    return d.assign(date=pd.to_datetime(d["date"], errors="coerce"))


def profile_frame(rows: list[dict], fetched_at: pd.Timestamp) -> pd.DataFrame:
    """Today's profile, stamped with when it was fetched (never history: SPEC-18 principle 3)."""
    cols = ["symbol", "companyName", "cik", "cusip", "isin", "exchange", "sector", "industry", "country", "ipoDate",
            "isActivelyTrading", "isEtf", "isFund", "isAdr"]
    d = pd.DataFrame(rows).reindex(columns=cols)
    return d.assign(provider="fmp", fetched_at=pd.Timestamp(fetched_at).tz_convert("UTC"),
                    ipoDate=pd.to_datetime(d["ipoDate"], errors="coerce"), cik=d["cik"].astype("string"),
                    cusip=d["cusip"].astype("string"))


def securities_frame(active: list[dict], delisted: pd.DataFrame, changes: pd.DataFrame, today
                     ) -> tuple[pd.DataFrame, dict]:
    """Vendor ``securities`` table (SPEC-17 §17.1 format) from active profiles + delisted list + symbol changes.
    A dead company whose ticker is live again (reused) cannot be fetched separately: it is excluded and counted."""
    today = pd.Timestamp(today).normalize()
    act = pd.DataFrame(active)
    live = set(act["symbol"]) if not act.empty else set()
    rows, reused = [], []
    for r in act.itertuples(index=False) if not act.empty else []:
        rows.append({"symbol": r.symbol, "exch_ticker": r.symbol, "cik": getattr(r, "cik", None),
                     "name": getattr(r, "companyName", ""),
                     "first_date": pd.to_datetime(getattr(r, "ipoDate", None), errors="coerce"),
                     "last_date": pd.NaT, "delist_reason": None, "delist_return": np.nan})
    for r in delisted.itertuples(index=False):
        if r.symbol in live:
            reused.append(r.symbol)
            continue
        rows.append({"symbol": r.symbol, "exch_ticker": r.symbol, "cik": None, "name": r.companyName,
                     "first_date": r.ipoDate, "last_date": r.delistedDate, "delist_reason": "delisted",
                     "delist_return": np.nan})
    sec = pd.DataFrame(rows)
    if sec.empty:
        return sec, {"active": 0, "delisted": 0, "reused_excluded": len(reused)}
    sec["first_date"] = sec["first_date"].fillna(pd.Timestamp("1990-01-02"))
    hist = []  # a renamed company keeps one panel symbol; its exchange ticker changes on the change date
    for c in changes.dropna(subset=["date"]).itertuples(index=False):
        if c.newSymbol in set(sec["symbol"]):
            hist.append({"symbol": c.newSymbol, "exch_ticker": c.oldSymbol, "valid_to": c.date})
    return sec, {"active": len(live), "delisted": int(sec["last_date"].notna().sum()),
                 "reused_excluded": len(reused), "reused_symbols": sorted(reused)[:20], "symbol_changes": len(hist)}


def statements_to_facts(rows: list[dict], statement: str, entity_of=_cik_entity) -> pd.DataFrame:
    """Statement rows → C5 rows. ``acceptedDate`` ('YYYY-MM-DD HH:MM:SS', Eastern) is the knowledge time."""
    out = []
    fields = STATEMENT_FIELDS[statement]
    for r in rows:
        ent = entity_of(r.get("cik"))
        if ent is None or not r.get("date"):
            continue
        end = pd.Timestamp(r["date"])
        acc = pd.Timestamp(r["acceptedDate"]).tz_localize(ET) if r.get("acceptedDate") else None
        period = str(r.get("period", ""))
        months = 12 if period == "FY" else 3
        doc = f"fmp:{r.get('symbol')}:{r['date']}:{period}:{r.get('acceptedDate') or r.get('filingDate')}"
        for src, canon in fields.items():
            v = r.get(src)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                continue
            out.append({"entity": ent, "field": f"fund:{canon}",
                        "period_start": pd.NaT if canon in INSTANT else end - pd.DateOffset(months=months)
                        + pd.Timedelta(days=1),
                        "period_end": end, "value": float(v), "unit": r.get("reportedCurrency", "USD"), "dims": "",
                        "source": "fmp", "doc_id": doc, "source_rank": 0 if period in ("FY", "Q1", "Q2", "Q3", "Q4")
                        else 2, "doc_time": acc if acc is not None else pd.NaT,
                        "available_at": filing_available_at(acc, r.get("filingDate")), "parser_version": 1})
    return pd.DataFrame(out)


INSIDER_CODE = re.compile(r"^([A-Z])-")


def insider_frame(rows: list[dict], entity_of=_cik_entity) -> pd.DataFrame:
    """``insider-trading/search`` → ``form4`` rows. Date-only filings: available 17:30 ET on ``filingDate``."""
    from quantfund.data.insiders import TX_COLUMNS

    out = []
    for r in rows:
        m = INSIDER_CODE.match(str(r.get("transactionType") or ""))
        code = m.group(1) if m else str(r.get("transactionType") or "")[:1]
        shares = float(r.get("securitiesTransacted") or 0)
        price = float(r["price"]) if r.get("price") not in (None, "") else np.nan
        acc = (r.get("url") or "").rsplit("/", 1)[-1].replace("-index.htm", "") or None
        out.append({"entity": entity_of(r.get("companyCik")), "owner": str(r.get("reportingCik") or "?").lstrip("0"),
                    "code": code, "acquired": r.get("acquisitionOrDisposition") == "A", "shares": shares,
                    "price": price, "raw_price": price, "repaired": False,
                    "value": shares * price if np.isfinite(price) else np.nan,
                    "date": pd.Timestamp(r["transactionDate"]), "plan": False,
                    "doc_id": acc or f"fmp:{r.get('symbol')}:{r.get('filingDate')}:{r.get('reportingCik')}",
                    "doc_time": pd.NaT, "available_at": filing_available_at(None, r.get("filingDate")),
                    "plan_known": False})
    return pd.DataFrame(out, columns=TX_COLUMNS + ["plan_known"])


CONGRESS_TYPES = {"purchase": "purchase", "sale": "sale", "sale (partial)": "partial_sale",
                  "sale (full)": "sale", "exchange": "exchange"}
ASSET_TYPES = {"stock": "ST", "stock option": "OP", "etf": "EF", "mutual fund": "MF", "corporate bond": "CS"}


def congress_frame(rows: list[dict], chamber: str) -> pd.DataFrame:
    from quantfund.data.congress import COLUMNS, available_at

    out = []
    for i, r in enumerate(rows):
        nums = [int(x.replace(",", "")) for x in re.findall(r"\$([\d,]+)", r.get("amount") or "")]
        filed = pd.Timestamp(r["disclosureDate"])
        out.append({"doc_id": f"fmp-{chamber}:{(r.get('link') or '').rsplit('/', 1)[-1] or r.get('disclosureDate')}",
                    "row": i, "member": f"{r.get('lastName', '')}, {r.get('firstName', '')}".strip(", "),
                    "district": r.get("district", ""), "owner": (r.get("owner") or "self").lower() or "self",
                    "asset": r.get("assetDescription", ""), "exch_ticker": r.get("symbol") or None,
                    "asset_type": ASSET_TYPES.get(str(r.get("assetType", "")).lower(), "OT"),
                    "type": CONGRESS_TYPES.get(str(r.get("type", "")).lower(), str(r.get("type", "")).lower()),
                    "tx_date": pd.Timestamp(r["transactionDate"]), "notification_date": pd.NaT,
                    "filed_date": filed, "amount_low": float(nums[0]) if nums else np.nan,
                    "amount_high": float(nums[1]) if len(nums) > 1 else (float(nums[0]) if nums else np.nan),
                    "description": r.get("comment") or None, "available_at": available_at(filed)})
    return pd.DataFrame(out, columns=COLUMNS)


# ------------------------------------------------------------------ fetchers (I/O)
def fetch_prices(c: JSONClient, symbol: str, start, end) -> tuple[pd.DataFrame, dict]:
    p = {"symbol": symbol, "from": str(pd.Timestamp(start).date()), "to": str(pd.Timestamp(end).date())}
    return prices_frame(symbol, c.get("historical-price-eod/full", p), c.get("historical-price-eod/dividend-adjusted", p),
                        c.get("splits", {"symbol": symbol}))


def fetch_universe(c: JSONClient, symbols: list[str], today=None) -> tuple[pd.DataFrame, dict]:
    """securities table: profiles of ``symbols`` (active) + every delisted company + symbol changes."""
    today = today or pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    active = [p for s in symbols for p in c.get("profile", {"symbol": s})]
    delisted = delisted_frame([r for page in c.paginate_page("delisted-companies", limit=100) for r in page])
    changes = symbol_changes_frame(c.get("symbol-change"))
    return securities_frame(active, delisted, changes, today)


@register
class FMPPriceFetcher:
    """``data.source: fmp`` — symbols from the config, raw bytes of all three endpoints bundled per symbol.
    Survivorship-unsafe unless the symbol list came from ``fetch_universe`` (then use ``csv_universe``)."""

    name: ClassVar[str] = "fmp"
    credentials: ClassVar[tuple[str, ...]] = ()
    cut: ClassVar[Cut] = Cut()
    survivorship_safe: ClassVar[bool] = False

    def __init__(self, client_: JSONClient | None = None):
        self.client = client_

    def transform_query(self, params: dict) -> Query:
        return Query.model_validate(params)

    def extract(self, q: Query, creds: Mapping[str, SecretStr]) -> RawPayload:  # pragma: no cover - network
        import json

        c = self.client or client()
        bundle = {}
        for s in q.symbols:
            p = {"symbol": s, "from": str(q.start), "to": str(q.end)}
            bundle[s] = {"full": c.get("historical-price-eod/full", p),
                         "divadj": c.get("historical-price-eod/dividend-adjusted", p),
                         "splits": c.get("splits", {"symbol": s})}
        return RawPayload.make(json.dumps(bundle, sort_keys=True).encode(), url=f"{BASE}/historical-price-eod/full")

    def transform(self, q: Query, raw: RawPayload) -> Panel:
        import json

        frames = []
        for s, b in sorted(json.loads(raw.content).items()):
            f, _ = prices_frame(s, b["full"], b["divadj"], b["splits"])
            frames.append(f[(f["date"] >= pd.Timestamp(q.start)) & (f["date"] <= pd.Timestamp(q.end))])
        return finish_ohlcv(pd.concat(frames, ignore_index=True), self.cut)


def write_universe(sec: pd.DataFrame, directory: str | Path) -> Path:
    """Write the securities table where ``csv_universe`` expects it (prices are fetched per symbol separately)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = sec.copy()
    for c in ("first_date", "last_date"):
        out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    out.to_csv(d / "securities.csv", index=False)
    return d / "securities.csv"


__all__ = ["BASE", "FMPPriceFetcher", "KEY_ENV", "client", "congress_frame", "delisted_frame", "fetch_prices",
           "fetch_universe", "insider_frame", "prices_frame", "profile_frame", "securities_frame",
           "statements_to_facts", "symbol_changes_frame", "write_universe"]
