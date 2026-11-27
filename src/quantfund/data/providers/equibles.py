"""Equibles REST API v1 (SPEC-18 §18.3). Base ``https://api.equibles.com/v1``; ``Authorization: Bearer eq_…``
(``QF_EQUIBLES_KEY``). Paging: ``limit`` ≤ 500 and ``offset``, with ``meta.hasMore``. Quota: 100 / 10k / 100k
requests a day by plan (shared with MCP); every page counts.

Endpoints and response fields from Equibles' OpenAPI spec (``api.equibles.com/openapi/v1.json``, read 2026-11-27):
  stocks/{t}/prices                 data[date, open, high, low, close, adjustedClose, volume, periodStart, partial],
                                    listingNotice{status, ticker, delistedOn, successorTicker}
  stocks/{t}/splits                 data[effectiveDate, numerator, denominator, priceHistoryAdjusted]
  stocks/{t}/dividends              data[exDate, amountPerShare, currency, recordDate, paymentDate]
  stocks/{t}                        ticker, exchange, currency, isin, cusip, companyName, securityType, sector,
                                    industry, cik, lei, fiscalYearEnd
  stocks/{t}/insider-transactions   data[transactionDate, filingDate, insiderName, role, transactionType,
                                    transactionCode, isOpenMarketTrade, isRule10b5One, shares, pricePerShare, value,
                                    sharesOwnedAfter, securityKind, securityTitle, ownershipForm]
  congress/trades                   data[transactionDate, filingDate, ticker, memberId, memberName, memberPosition,
                                    transactionType, assetName, assetType, subholding, ownerType, amountFrom, amountTo]
  stocks/{t}/short-interest         data[settlementDate, shortPosition, changeInShortPosition, averageDailyVolume,
                                    daysToCover]
  stocks/{t}/fails-to-deliver       data[settlementDate, quantity, price, value]
  stocks/{t}/beneficial-ownership   data[filerName, filerCik, filingType, isAmendment, eventDate, filingDate,
                                    accessionNumber, shares, percentOfClass, changeShares, status, …]
  stocks/{t}/financial-facts/{concept}  quarterly[]/annual[]: fiscalPeriod, value, periodStart, periodEnd,
                                    filedDate, form, documentId, splitBasis, basis
Insider rows carry ``isRule10b5One``, so this is the preferred vendor source for the insider signal.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import ClassVar

import numpy as np
import pandas as pd
from pydantic import SecretStr

from quantfund.core.calendar import business_sessions, close_time_utc
from quantfund.data.adapters.base import Cut, Query, RawPayload, finish_ohlcv, register
from quantfund.data.adapters.sec import filing_available_at
from quantfund.data.panel import Panel
from quantfund.data.providers.http import JSONClient
from quantfund.data.providers.prices import OHLCV, to_raw

BASE = "https://api.equibles.com/v1"
KEY_ENV = "QF_EQUIBLES_KEY"
SHORT_INTEREST_LAG_SESSIONS = 8  # FINRA disseminates ~7 business days after settlement: conservative
FTD_LAG_DAYS = 30  # SEC publishes fails-to-deliver twice a month, about two weeks after each half: conservative
CONCEPTS = {"revenue": "revenue", "gross-profit": "gross_profit", "operating-income": "operating_income",
            "net-income": "net_income", "total-assets": "assets", "total-liabilities": "liabilities",
            "stockholders-equity": "equity", "operating-cash-flow": "cfo"}
INSTANT = {"assets", "liabilities", "equity"}
FORM_RANK = {"10-K": 0, "10-Q": 0, "20-F": 0, "40-F": 0, "10-K/A": 0, "10-Q/A": 0, "8-K": 1, "6-K": 1}


def client(**kw) -> JSONClient:
    return JSONClient("equibles", BASE, KEY_ENV, auth=lambda k: {"Authorization": f"Bearer {k}"}, **kw)


def _data(resp: dict | list) -> list[dict]:
    if isinstance(resp, list):
        return [r for page in resp for r in (page.get("data", []) if isinstance(page, dict) else [page])]
    return resp.get("data", [])


# ------------------------------------------------------------------ pure parsers
def prices_frame(symbol: str, prices: dict | list, splits: dict | list) -> tuple[pd.DataFrame, dict]:
    """``prices`` / ``splits``: one response or a list of pages. Raw bars rebuilt from split-adjusted bars."""
    rows = [r for r in _data(prices) if not r.get("partial")]  # a forming bar is never a fact
    f = pd.DataFrame(rows)
    notice = (prices[0] if isinstance(prices, list) and prices else prices).get("listingNotice") \
        if isinstance(prices, (dict, list)) and prices else None
    if f.empty:
        return pd.DataFrame(columns=OHLCV), {"rows": 0, "listing_notice": notice}
    f = f.assign(date=pd.to_datetime(f["date"])).rename(columns={"adjustedClose": "adj_close"})
    f = f[["date", "open", "high", "low", "close", "adj_close", "volume"]].drop_duplicates("date")
    f["adj_close"] = f["adj_close"].fillna(f["close"])
    sp = pd.DataFrame(_data(splits))
    sp = (sp.assign(date=pd.to_datetime(sp["effectiveDate"]), ratio=sp["numerator"] / sp["denominator"])
          [["date", "ratio"]] if not sp.empty else pd.DataFrame(columns=["date", "ratio"]))
    raw, adjusted = to_raw(f, sp)
    raw["symbol"] = symbol
    return raw[OHLCV], {"rows": len(raw), "splits": len(sp), "splits_not_adjusted": int((~adjusted).sum()),
                        "listing_notice": notice}


def delisting_from_notice(notice: dict | None) -> dict | None:
    """``listingNotice`` → a securities-table update (last date, successor), or None while listed."""
    if not notice or not notice.get("delistedOn"):
        return None
    return {"symbol": notice.get("ticker"), "last_date": pd.Timestamp(notice["delistedOn"]),
            "delist_reason": notice.get("status"), "successor": notice.get("successorTicker")}


def profile_frame(resp: dict, fetched_at: pd.Timestamp) -> pd.DataFrame:
    cols = ["ticker", "companyName", "cik", "cusip", "isin", "lei", "exchange", "sector", "industry", "securityType",
            "fiscalYearEnd"]
    d = pd.DataFrame([resp]).reindex(columns=cols).rename(columns={"ticker": "symbol"})
    return d.assign(provider="equibles", fetched_at=pd.Timestamp(fetched_at).tz_convert("UTC"),
                    cik=d["cik"].astype("string"), cusip=d["cusip"].astype("string"))


def facts_frame(resp: dict, concept: str, entity: str) -> pd.DataFrame:
    """``financial-facts/{concept}`` → C5 rows. One row per (period, document): a restatement is a new row."""
    canon = CONCEPTS.get(concept, concept.replace("-", "_"))
    out = []
    for block in ("quarterly", "annual"):
        for r in resp.get(block, []) or []:
            if r.get("value") is None or not r.get("periodEnd") or r.get("summed"):
                continue  # a value Equibles summed from other periods is derived, not reported
            out.append({"entity": entity, "field": f"fund:{canon}",
                        "period_start": pd.NaT if canon in INSTANT else pd.to_datetime(r.get("periodStart")),
                        "period_end": pd.Timestamp(r["periodEnd"]), "value": float(r["value"]),
                        "unit": resp.get("unit", ""), "dims": "", "source": "equibles",
                        "doc_id": str(r.get("documentId") or f"{r.get('form')}:{r.get('filedDate')}"),
                        "source_rank": FORM_RANK.get(str(r.get("form", "")), 2), "doc_time": pd.NaT,
                        "available_at": filing_available_at(None, r.get("filedDate")), "parser_version": 1})
    df = pd.DataFrame(out)
    return df.drop_duplicates(["entity", "field", "period_start", "period_end", "doc_id"]) if len(df) else df


ACQUIRED = {"Buy", "Award", "Conversion", "Exercise", "Gift received", "Inheritance"}


def insider_frame(resp: dict | list, entity: str) -> pd.DataFrame:
    from quantfund.data.insiders import TX_COLUMNS

    out = []
    for i, r in enumerate(_data(resp)):
        shares = float(r.get("shares") or 0)
        price = float(r["pricePerShare"]) if r.get("pricePerShare") is not None else np.nan
        code = (r.get("transactionCode") or "").strip()[:1] or ("P" if r.get("transactionType") == "Buy" else "")
        out.append({"entity": entity, "owner": r.get("insiderName", "?"), "code": code,
                    "acquired": r.get("transactionType") in ACQUIRED or code in ("P", "A", "M"),
                    "shares": shares, "price": price, "raw_price": price, "repaired": False,
                    "value": float(r["value"]) if r.get("value") is not None else (shares * price
                                                                                   if np.isfinite(price) else np.nan),
                    "date": pd.Timestamp(r["transactionDate"]), "plan": bool(r.get("isRule10b5One")),
                    "doc_id": f"eq:{entity}:{r.get('filingDate')}:{r.get('insiderName')}:{i}", "doc_time": pd.NaT,
                    "available_at": filing_available_at(None, r.get("filingDate")), "plan_known": True})
    return pd.DataFrame(out, columns=TX_COLUMNS + ["plan_known"])


CONGRESS_TYPES = {"Purchase": "purchase", "Sale": "sale", "SalePartial": "partial_sale", "Exchange": "exchange"}
ASSET_TYPES = {"Stock": "ST", "StockOption": "OP", "Etf": "EF", "MutualFund": "MF", "Bond": "CS"}


def congress_frame(resp: dict | list) -> pd.DataFrame:
    from quantfund.data.congress import COLUMNS, available_at

    out = []
    for i, r in enumerate(_data(resp)):
        filed = pd.Timestamp(r["filingDate"])
        typ = str(r.get("transactionType", ""))
        out.append({"doc_id": f"eq-congress:{r.get('memberId')}:{r.get('filingDate')}", "row": i,
                    "member": r.get("memberName", ""), "district": r.get("memberPosition", ""),
                    "owner": str(r.get("ownerType") or "self").lower(), "asset": r.get("assetName", ""),
                    "exch_ticker": r.get("ticker") or None,
                    "asset_type": ASSET_TYPES.get(str(r.get("assetType", "")), str(r.get("assetType") or "OT")[:2]
                                                  .upper()),
                    "type": CONGRESS_TYPES.get(typ, typ.lower()), "tx_date": pd.Timestamp(r["transactionDate"]),
                    "notification_date": pd.NaT, "filed_date": filed,
                    "amount_low": float(r["amountFrom"]) if r.get("amountFrom") is not None else np.nan,
                    "amount_high": float(r["amountTo"]) if r.get("amountTo") is not None else np.nan,
                    "description": r.get("subholding") or None, "available_at": available_at(filed)})
    return pd.DataFrame(out, columns=COLUMNS)


def _sessions_after(d: pd.Timestamp, n: int) -> pd.Timestamp:
    s = business_sessions(d + pd.Timedelta(days=1), d + pd.Timedelta(days=3 * n + 10))
    return close_time_utc(s[n - 1])


def short_interest_frame(resp: dict | list, entity: str) -> pd.DataFrame:
    out = [{"entity": entity, "settlement_date": pd.Timestamp(r["settlementDate"]),
            "short_position": float(r.get("shortPosition") or 0),
            "change": float(r["changeInShortPosition"]) if r.get("changeInShortPosition") is not None else np.nan,
            "avg_daily_volume": float(r["averageDailyVolume"]) if r.get("averageDailyVolume") is not None else np.nan,
            "days_to_cover": float(r["daysToCover"]) if r.get("daysToCover") is not None else np.nan,
            "source": "equibles",
            "available_at": _sessions_after(pd.Timestamp(r["settlementDate"]), SHORT_INTEREST_LAG_SESSIONS)}
           for r in _data(resp)]
    return pd.DataFrame(out, columns=["entity", "settlement_date", "short_position", "change", "avg_daily_volume",
                                      "days_to_cover", "source", "available_at"])


def ftd_frame(resp: dict | list, entity: str) -> pd.DataFrame:
    out = [{"entity": entity, "settlement_date": pd.Timestamp(r["settlementDate"]),
            "quantity": float(r.get("quantity") or 0),
            "price": float(r["price"]) if r.get("price") is not None else np.nan, "source": "equibles",
            "available_at": filing_available_at(None, pd.Timestamp(r["settlementDate"]) + pd.Timedelta(days=FTD_LAG_DAYS))}
           for r in _data(resp)]
    return pd.DataFrame(out, columns=["entity", "settlement_date", "quantity", "price", "source", "available_at"])


def beneficial_ownership_frame(resp: dict | list, entity: str) -> pd.DataFrame:
    """13D/13G stakes (input for SPEC-17 §17.4). Keyed by accession: each amendment is its own row."""
    out = [{"entity": entity, "doc_id": r.get("accessionNumber") or f"eq-bo:{r.get('filerCik')}:{r.get('filingDate')}",
            "filer_cik": str(r.get("filerCik") or ""), "filer_name": r.get("filerName", ""),
            "kind": "13D" if "13D" in str(r.get("filingType", "")).upper() else "13G",
            "amendment": bool(r.get("isAmendment")),
            "event_date": pd.to_datetime(r.get("eventDate")), "filed_date": pd.Timestamp(r["filingDate"]),
            "shares": float(r["shares"]) if r.get("shares") is not None else np.nan,
            "pct": float(r["percentOfClass"]) if r.get("percentOfClass") is not None else np.nan,
            "source": "equibles", "available_at": filing_available_at(None, r["filingDate"])}
           for r in _data(resp)]
    return pd.DataFrame(out, columns=["entity", "doc_id", "filer_cik", "filer_name", "kind", "amendment", "event_date",
                                      "filed_date", "shares", "pct", "source", "available_at"])


# ------------------------------------------------------------------ fetchers (I/O)
def fetch_prices(c: JSONClient, symbol: str, start, end) -> tuple[pd.DataFrame, dict]:
    p = {"startDate": str(pd.Timestamp(start).date()), "endDate": str(pd.Timestamp(end).date()), "interval": "day"}
    pages = list(c.paginate_offset(f"stocks/{symbol}/prices", p))
    splits = list(c.paginate_offset(f"stocks/{symbol}/splits"))
    return prices_frame(symbol, pages, splits)


@register
class EquiblesPriceFetcher:
    """``data.source: equibles``. Survivorship-unsafe for a hand-picked symbol list (SPEC-17 §17.1)."""

    name: ClassVar[str] = "equibles"
    credentials: ClassVar[tuple[str, ...]] = ()
    cut: ClassVar[Cut] = Cut()
    survivorship_safe: ClassVar[bool] = False

    def __init__(self, client_: JSONClient | None = None):
        self.client = client_

    def transform_query(self, params: dict) -> Query:
        return Query.model_validate(params)

    def extract(self, q: Query, creds: Mapping[str, SecretStr]) -> RawPayload:  # pragma: no cover - network
        c = self.client or client()
        bundle = {}
        for s in q.symbols:
            p = {"startDate": str(q.start), "endDate": str(q.end), "interval": "day"}
            bundle[s] = {"prices": list(c.paginate_offset(f"stocks/{s}/prices", p)),
                         "splits": list(c.paginate_offset(f"stocks/{s}/splits"))}
        return RawPayload.make(json.dumps(bundle, sort_keys=True).encode(), url=f"{BASE}/stocks/{{t}}/prices")

    def transform(self, q: Query, raw: RawPayload) -> Panel:
        frames = []
        for s, b in sorted(json.loads(raw.content).items()):
            f, _ = prices_frame(s, b["prices"], b["splits"])
            frames.append(f[(f["date"] >= pd.Timestamp(q.start)) & (f["date"] <= pd.Timestamp(q.end))])
        return finish_ohlcv(pd.concat(frames, ignore_index=True), self.cut)
