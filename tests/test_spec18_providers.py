"""SPEC-18 data providers (FMP, Equibles) and the operational data schema. Fixtures follow each provider's documented
response shapes (FMP stable-API pages; Equibles OpenAPI v1)."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

from quantfund.backtest.engine import BacktestConfig, run_backtest
from quantfund.data import schema
from quantfund.data.adapters.base import Cut, conformance, finish_ohlcv
from quantfund.data.facts import FactTable
from quantfund.data.providers import equibles, fmp
from quantfund.data.providers.http import JSONClient, ProviderError
from quantfund.data.providers.ingest import collect, ingest
from quantfund.data.providers.prices import detect_split_adjusted, to_raw
from quantfund.data.store import ParquetStore

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ fake HTTP
class Fake:
    def __init__(self, routes, statuses=None):
        self.routes, self.statuses, self.calls = routes, list(statuses or []), []

    def __call__(self, url, headers):
        u = urlparse(url)
        self.calls.append((u.path, parse_qs(u.query), headers))
        if self.statuses:
            st = self.statuses.pop(0)
            if st != 200:
                return st, {"Retry-After": "0"}, json.dumps({"error": {"code": "x", "message": "slow down"}}).encode()
        for key, body in self.routes.items():
            if u.path.endswith(key):
                b = body(parse_qs(u.query)) if callable(body) else body
                return 200, {}, json.dumps(b).encode()
        return 404, {}, json.dumps({"error": {"code": "not_found", "message": f"no route {u.path}"}}).encode()


def _client(provider, routes, tmp_path=None, statuses=None):
    t = Fake(routes, statuses)
    mk = fmp.client if provider == "fmp" else equibles.client
    return mk(api_key="SECRET-KEY-123", transport=t, cache_dir=tmp_path, min_interval=0, sleep=lambda s: None), t


# ------------------------------------------------------------------ 18.1 http
def test_ac_18_1_1_keys_never_archived_or_in_urls(tmp_path):
    c, t = _client("fmp", {"profile": [{"symbol": "AAPL"}]}, tmp_path)
    c.get("profile", {"symbol": "AAPL", "apikey": "SECRET-KEY-123"})
    assert t.calls[0][2]["apikey"] == "SECRET-KEY-123"  # sent in the header
    for f in tmp_path.iterdir():
        assert b"SECRET-KEY-123" not in f.read_bytes()
    e, te = _client("equibles", {"/v1/stocks/AAPL": {"ticker": "AAPL"}}, tmp_path / "eq")
    e.get("stocks/AAPL")
    assert te.calls[0][2]["Authorization"] == "Bearer SECRET-KEY-123" and "SECRET" not in te.calls[0][0]


def test_ac_18_1_2_retry_errors_and_pagination():
    c, t = _client("fmp", {"profile": [{"symbol": "AAPL"}]}, statuses=[429, 200])
    assert c.get("profile", {"symbol": "AAPL"}) == [{"symbol": "AAPL"}] and len(t.calls) == 2
    bad = JSONClient("x", "https://x", "NOPE", auth=lambda k: {}, api_key="k",
                     transport=lambda u, h: (401, {}, b'{"error":{"code":"unauthorized","message":"bad key"}}'),
                     min_interval=0)
    with pytest.raises(ProviderError, match="bad key"):
        bad.get("p")
    with pytest.raises(ProviderError, match="QF_NONE"):
        JSONClient("x", "https://x", "QF_NONE", auth=lambda k: {}, api_key="").get("p")
    pages = {0: [1] * 100, 1: [1] * 100, 2: [1] * 7}
    c2, t2 = _client("fmp", {"delisted-companies": lambda q: pages[int(q["page"][0])]})
    assert sum(len(p) for p in c2.paginate_page("delisted-companies", limit=100)) == 207 and len(t2.calls) == 3

    def eq_page(q):
        off = int(q["offset"][0])
        data = [{"i": i} for i in range(off, min(off + 500, 1200))]
        return {"data": data, "meta": {"hasMore": off + 500 < 1200}}
    e, te = _client("equibles", {"x": eq_page})
    assert sum(len(p["data"]) for p in e.paginate_offset("x")) == 1200 and len(te.calls) == 3


# ------------------------------------------------------------------ 18.2 prices
def _bars(split_adjusted: bool):
    dates = pd.bdate_range("2020-08-20", "2020-09-10")
    raw = np.where(dates < "2020-08-31", 480.0, 120.0) + np.arange(len(dates)) * 0.1
    vol_raw = np.where(dates < "2020-08-31", 1e6, 4e6)
    f = np.where(dates < "2020-08-31", 4.0, 1.0) if split_adjusted else 1.0
    return dates, raw, vol_raw, pd.DataFrame({"date": dates, "open": raw / f, "high": raw / f, "low": raw / f,
                                              "close": raw / f, "adj_close": raw / f, "volume": vol_raw * f})


def test_ac_18_2_1_raw_prices_rebuilt_across_a_split():
    dates, raw, vol_raw, adj = _bars(True)
    splits = pd.DataFrame({"date": [pd.Timestamp("2020-08-31")], "ratio": [4.0]})
    out, flags = to_raw(adj, splits)
    assert bool(flags.iloc[0]) and np.allclose(out["close"], raw) and np.allclose(out["volume"], vol_raw)
    p = finish_ohlcv(out.assign(symbol="AAPL"), Cut())
    hold = pd.DataFrame({"AAPL": 1.0}, index=p.dates)
    hold.iloc[1:] = np.nan
    res = run_backtest(p, hold, BacktestConfig(max_participation=None, cost_model=__import__(
        "quantfund.costs.models", fromlist=["CostModel"]).CostModel(commission_bps=0, half_spread_bps=0, impact_eta=0)))
    r = res.returns.loc["2020-08-31"]
    expected = (raw[dates.get_loc(pd.Timestamp("2020-08-31"))] * 4) / raw[dates.get_loc(pd.Timestamp("2020-08-28"))] - 1
    assert r == pytest.approx(expected, abs=1e-3)  # the split is neutral: no fake −75% day


def test_ac_18_2_2_detect_split_adjusted():
    splits = pd.DataFrame({"date": [pd.Timestamp("2020-08-31")], "ratio": [4.0]})
    for adjusted in (True, False):
        _, _, _, bars = _bars(adjusted)
        assert bool(detect_split_adjusted(bars.set_index("date")["close"], splits).iloc[0]) is adjusted
    _, raw, _, bars = _bars(False)
    out, _ = to_raw(bars, splits)
    assert np.allclose(out["close"], raw)  # an unadjusted series is left alone


FMP_FULL = [{"symbol": "AAPL", "date": "2020-08-28", "open": 125.0, "high": 126.0, "low": 124.0, "close": 124.8,
             "volume": 4.0e8, "change": 0.1, "changePercent": 0.1, "vwap": 125.0},
            {"symbol": "AAPL", "date": "2020-08-31", "open": 127.0, "high": 131.0, "low": 126.0, "close": 129.0,
             "volume": 2.2e8, "change": 4.2, "changePercent": 3.4, "vwap": 129.0}]
FMP_DIVADJ = [{"symbol": "AAPL", "date": "2020-08-28", "adjOpen": 122.0, "adjHigh": 123.0, "adjLow": 121.0,
               "adjClose": 121.8, "volume": 4.0e8},
              {"symbol": "AAPL", "date": "2020-08-31", "adjOpen": 124.0, "adjHigh": 128.0, "adjLow": 123.0,
               "adjClose": 126.0, "volume": 2.2e8}]
FMP_SPLITS = [{"symbol": "AAPL", "date": "2020-08-31", "numerator": 4, "denominator": 1, "splitType": "stock-split"}]


def test_fmp_prices_frame_and_conformance():
    f, rep = fmp.prices_frame("AAPL", FMP_FULL, FMP_DIVADJ, FMP_SPLITS)
    assert f.set_index("date").loc["2020-08-28", "close"] == pytest.approx(124.8 * 4)  # raw pre-split
    assert f.set_index("date").loc["2020-08-31", "adj_close"] == 126.0 and rep["splits"] == 1
    from quantfund.data.adapters.base import RawPayload

    raw = RawPayload.make(json.dumps({"AAPL": {"full": FMP_FULL, "divadj": FMP_DIVADJ, "splits": FMP_SPLITS}}).encode(),
                          url="fixture")
    conformance(fmp.FMPPriceFetcher(), raw, {"symbols": ["AAPL"], "start": "2020-08-28", "end": "2020-08-31"})


def test_ac_18_2_3_fmp_statements_timed_from_acceptance():
    rows = [{"date": "2025-09-27", "symbol": "AAPL", "reportedCurrency": "USD", "cik": "0000320193",
             "filingDate": "2025-10-31", "acceptedDate": "2025-10-31 06:01:26", "fiscalYear": "2025", "period": "FY",
             "revenue": 416161000000, "grossProfit": 195201000000, "operatingIncome": 133050000000,
             "netIncome": 112010000000, "weightedAverageShsOut": 14948500000}]
    df = fmp.statements_to_facts(rows, "income-statement")
    assert set(df["field"]) == {"fund:revenue", "fund:gross_profit", "fund:operating_income", "fund:net_income",
                                "fund:shares_out"}
    assert (df["available_at"] == pd.Timestamp("2025-10-31 10:01:26", tz="UTC")).all()  # 06:01 EDT = 10:01 UTC
    ft = FactTable(df)
    assert not schema.validate("fundamentals", ft.df)
    gp = df.set_index("field").loc["fund:gross_profit"]
    assert gp["period_start"] == pd.Timestamp("2024-09-28") and gp["entity"] == "CIK0000320193"


def test_ac_18_2_4_fmp_securities_marks_delisted_and_excludes_reused():
    active = [{"symbol": "AAPL", "cik": "0000320193", "companyName": "Apple Inc.", "ipoDate": "1980-12-12"},
              {"symbol": "CCIX", "cik": "0000999999", "companyName": "New Co", "ipoDate": "2026-08-01"}]
    delisted = fmp.delisted_frame([
        {"symbol": "CCIX", "companyName": "Churchill Capital Corp IX", "exchange": "NASDAQ", "ipoDate": "2007-03-01",
         "delistedDate": "2026-07-28"},
        {"symbol": "DEAD", "companyName": "Dead Corp", "exchange": "NYSE", "ipoDate": "2001-01-02",
         "delistedDate": "2019-05-01"}])
    changes = fmp.symbol_changes_frame([{"date": "2026-07-28", "companyName": "Apple", "oldSymbol": "APL",
                                         "newSymbol": "AAPL"}])
    sec, rep = fmp.securities_frame(active, delisted, changes, "2026-11-27")
    assert rep["reused_excluded"] == 1 and rep["reused_symbols"] == ["CCIX"] and rep["delisted"] == 1
    assert sec.set_index("symbol").loc["DEAD", "last_date"] == pd.Timestamp("2019-05-01")
    assert not schema.validate("securities", sec)
    out = fmp.write_universe(sec, Path(__import__("tempfile").mkdtemp()))
    from quantfund.data.secmaster_build import assemble, from_vendor, load_securities

    sm, _ = assemble(from_vendor(*load_securities(out.parent)), today="2026-11-27")
    assert sm.resolve("ticker", "DEAD", "2015-01-02") is not None and sm.resolve("ticker", "DEAD", "2020-01-02") is None


def test_fmp_insiders_and_congress():
    ins = fmp.insider_frame([{"symbol": "TRMK", "filingDate": "2026-07-30", "transactionDate": "2026-07-28",
                              "reportingCik": "0001661867", "companyCik": "0000036146", "transactionType": "P-Purchase",
                              "securitiesOwned": 62959, "reportingName": "Tate Granville Jr",
                              "typeOfOwner": "officer: Secretary", "acquisitionOrDisposition": "A",
                              "directOrIndirect": "D", "formType": "4", "securitiesTransacted": 1608, "price": 31.5,
                              "securityName": "Common Stock",
                              "url": "https://www.sec.gov/Archives/edgar/data/36146/000003614626000087/"
                                     "0000036146-26-000087-index.htm"}])
    r = ins.iloc[0]
    assert r["code"] == "P" and r["acquired"] and not r["plan_known"] and r["doc_id"] == "0000036146-26-000087"
    assert r["available_at"] == pd.Timestamp("2026-07-30 21:30", tz="UTC")  # 17:30 EDT on the filing date
    assert not schema.validate("form4", ins)
    cg = fmp.congress_frame([{"symbol": "AAPL", "senateID": "C001120", "disclosureDate": "2026-07-17",
                              "transactionDate": "2026-06-01", "firstName": "Dan", "lastName": "Crenshaw",
                              "office": "Dan Crenshaw", "district": "TX02", "owner": "", "assetDescription": "Apple Inc",
                              "assetType": "Stock", "type": "Sale", "amount": "$1,001 - $15,000",
                              "capitalGainsOver200USD": "False", "comment": "",
                              "link": "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/2026/20035024.pdf"}],
                             "house")
    c0 = cg.iloc[0]
    assert (c0["type"], c0["asset_type"], c0["amount_low"], c0["amount_high"], c0["owner"]) == \
        ("sale", "ST", 1001.0, 15000.0, "self")
    assert c0["member"] == "Crenshaw, Dan" and not schema.validate("congress", cg)


# ------------------------------------------------------------------ 18.3 Equibles
EQ_PRICES = {"ticker": "AAPL", "exchange": "XNAS", "currency": "USD",
             "listingNotice": {"status": "Delisted", "ticker": "AAPL", "delistedOn": "2030-01-02",
                               "successorTicker": "AAPL2"},
             "data": [{"date": "2020-08-31", "open": 127.0, "high": 131.0, "low": 126.0, "close": 129.0,
                       "adjustedClose": 126.0, "volume": 220000000, "periodStart": "2020-08-31", "partial": False},
                      {"date": "2020-08-28", "open": 125.0, "high": 126.0, "low": 124.0, "close": 124.8,
                       "adjustedClose": 121.8, "volume": 400000000, "periodStart": "2020-08-28", "partial": False},
                      {"date": "2020-09-01", "open": 130.0, "high": 130.0, "low": 130.0, "close": 130.0,
                       "adjustedClose": 130.0, "volume": 1, "periodStart": "2020-09-01", "partial": True}],
             "meta": {"limit": 500, "offset": 0, "count": 3, "hasMore": False}}
EQ_SPLITS = {"data": [{"effectiveDate": "2020-08-31", "numerator": 4, "denominator": 1, "priceHistoryAdjusted": True}],
             "meta": {"hasMore": False}}


def test_equibles_prices_partial_bar_and_delisting():
    f, rep = equibles.prices_frame("AAPL", EQ_PRICES, EQ_SPLITS)
    assert len(f) == 2  # the forming bar is never a fact
    assert f.set_index("date").loc["2020-08-28", "close"] == pytest.approx(124.8 * 4)
    d = equibles.delisting_from_notice(rep["listing_notice"])
    assert d["last_date"] == pd.Timestamp("2030-01-02") and d["successor"] == "AAPL2"
    from quantfund.data.adapters.base import RawPayload

    raw = RawPayload.make(json.dumps({"AAPL": {"prices": [EQ_PRICES], "splits": [EQ_SPLITS]}}).encode(), url="f")
    conformance(equibles.EquiblesPriceFetcher(), raw, {"symbols": ["AAPL"], "start": "2020-08-28",
                                                         "end": "2020-08-31"})


def test_ac_18_3_1_equibles_insiders_carry_plan_flag():
    resp = {"data": [{"transactionDate": "2026-03-02", "filingDate": "2026-03-04", "insiderName": "Doe Jane",
                      "role": "CFO", "transactionType": "Buy", "transactionCode": "P", "isOpenMarketTrade": True,
                      "isRule10b5One": False, "shares": 1000, "pricePerShare": 50.0, "value": 50000.0,
                      "sharesOwnedAfter": 9000, "securityKind": "Common", "securityTitle": "Common Stock",
                      "ownershipForm": "Direct"},
                     {"transactionDate": "2026-03-02", "filingDate": "2026-03-04", "insiderName": "Roe Rick",
                      "role": "CEO", "transactionType": "Sell", "transactionCode": "S", "isOpenMarketTrade": True,
                      "isRule10b5One": True, "shares": 500, "pricePerShare": 51.0, "value": 25500.0}]}
    df = equibles.insider_frame(resp, "CIK0000000001")
    assert list(df["plan"]) == [False, True] and list(df["code"]) == ["P", "S"] and df["plan_known"].all()
    assert list(df["acquired"]) == [True, False]
    assert (df["available_at"] == pd.Timestamp("2026-03-04 22:30", tz="UTC")).all()  # 17:30 EST
    assert not schema.validate("form4", df)


def test_ac_18_3_2_equibles_facts_are_c5_and_amendments_are_rows():
    resp = {"ticker": "AAPL", "concept": "gross-profit", "unit": "USD",
            "quarterly": [{"fiscalPeriod": "Q1", "value": 50.0, "periodStart": "2025-09-28", "periodEnd": "2025-12-27",
                           "filedDate": "2026-01-30", "form": "10-Q", "documentId": "d1", "summed": False},
                          {"fiscalPeriod": "Q1", "value": 49.0, "periodStart": "2025-09-28", "periodEnd": "2025-12-27",
                           "filedDate": "2026-03-01", "form": "10-Q/A", "documentId": "d2", "summed": False},
                          {"fiscalPeriod": "Q4", "value": 60.0, "periodStart": "2025-06-29", "periodEnd": "2025-09-27",
                           "filedDate": "2025-10-31", "form": "10-K", "documentId": "d0", "summed": True}],
            "annual": []}
    df = equibles.facts_frame(resp, "gross-profit", "CIK0000320193")
    ft = FactTable(df)
    assert len(ft.df) == 2 and set(ft.df["doc_id"]) == {"d1", "d2"}  # the summed (derived) value is not a fact
    asof = ft.as_of(pd.Timestamp("2026-02-15", tz="UTC")).df
    assert list(asof["value"]) == [50.0]  # the amendment is invisible before it was filed
    assert not schema.validate("fundamentals", ft.df)


def test_ac_18_3_3_short_interest_and_ftd_lags():
    si = equibles.short_interest_frame({"data": [{"settlementDate": "2026-10-15", "shortPosition": 1e6,
                                                  "changeInShortPosition": 1e4, "averageDailyVolume": 2e5,
                                                  "daysToCover": 5.0}]}, "CIK1")
    from quantfund.core.calendar import business_sessions, close_time_utc

    eighth = business_sessions("2026-10-16", "2026-11-30")[7]
    assert si["available_at"].iloc[0] == close_time_utc(eighth)
    ftd = equibles.ftd_frame({"data": [{"settlementDate": "2026-10-01", "quantity": 5000, "price": 10.0,
                                        "value": 50000.0}]}, "CIK1")
    assert ftd["available_at"].iloc[0] > pd.Timestamp("2026-10-31", tz="UTC")
    assert not schema.validate("short_interest", si) and not schema.validate("fails_to_deliver", ftd)
    bo = equibles.beneficial_ownership_frame({"data": [{"filerName": "Elliott", "filerCik": "1791786",
                                                        "filingType": "SC 13D", "isAmendment": False,
                                                        "eventDate": "2026-09-01", "filingDate": "2026-09-08",
                                                        "accessionNumber": "0000950170-26-000001", "shares": 5e6,
                                                        "percentOfClass": 5.4}]}, "CIK1")
    assert bo.iloc[0]["kind"] == "13D" and not schema.validate("beneficial_ownership", bo)


def test_equibles_congress():
    cg = equibles.congress_frame({"data": [{"transactionDate": "2026-05-01", "filingDate": "2026-06-10",
                                            "ticker": "NVDA", "memberId": "6f1c", "memberName": "Pelosi, Nancy",
                                            "memberPosition": "Representative", "transactionType": "Purchase",
                                            "assetName": "NVIDIA Corp", "assetType": "Stock", "subholding": None,
                                            "ownerType": "Spouse", "amountFrom": 1000001, "amountTo": 5000000}]})
    r = cg.iloc[0]
    assert (r["type"], r["asset_type"], r["owner"], r["amount_low"]) == ("purchase", "ST", "spouse", 1000001.0)
    assert not schema.validate("congress", cg)


# ------------------------------------------------------------------ ingestion end to end (fake provider)
def test_ingest_validates_and_appends(tmp_path):
    routes = {"/v1/stocks/AAPL": {"ticker": "AAPL", "cik": "320193", "companyName": "Apple Inc.",
                                  "exchange": "XNAS", "cusip": "037833100"},
              "/v1/stocks/AAPL/short-interest": {"data": [{"settlementDate": "2026-10-15", "shortPosition": 1e6}],
                                                 "meta": {"hasMore": False}}}
    c, _ = _client("equibles", routes, tmp_path / "raw")
    st = ParquetStore(tmp_path / "store")
    df, rep = ingest("equibles", "short_interest", ["AAPL"], st, c, start="2026-01-01", end="2026-11-01")
    assert rep["written"] == 1 and st.read("short_interest")["entity"].iloc[0] == "CIK0000320193"
    ingest("equibles", "short_interest", ["AAPL"], st, c, start="2026-01-01", end="2026-11-01")
    assert len(st.read("short_interest")) == 1  # append-only and idempotent on the key
    with pytest.raises(ProviderError, match="does not provide"):
        collect("fmp", "short_interest", ["AAPL"], c)


# ------------------------------------------------------------------ 18.4 schema
def test_ac_18_4_2_every_persisted_name_is_registered():
    from quantfund.devtools import docgen

    mods = docgen.scan_modules(ROOT / "src" / "quantfund")
    names = {s for m in mods.values() for s in m.stores}
    missing = sorted(n for n in names if not schema.registered(n))
    assert not missing, f"undocumented datasets / state files: {missing}"


def test_schema_registry_is_well_formed():
    for sc in schema.SCHEMAS:
        assert sc.kind in ("store", "state", "research", "report"), sc.name
        assert all(c.dtype in schema.DTYPES for c in sc.columns.values()), sc.name
        assert set(sc.key) <= set(sc.columns), sc.name
        if sc.kind == "store":
            assert sc.knowledge_time is None or sc.columns[sc.knowledge_time].dtype == "ts_utc", sc.name
    bad = pd.DataFrame({"date": ["2020-01-01"], "symbol": ["A"]})
    assert any("missing column" in i for i in schema.validate("prices", bad))


def test_ac_18_4_1_every_provider_parser_output_validates():
    frames = {
        "prices": [finish_ohlcv(fmp.prices_frame("AAPL", FMP_FULL, FMP_DIVADJ, FMP_SPLITS)[0], Cut()).frame,
                   finish_ohlcv(equibles.prices_frame("AAPL", EQ_PRICES, EQ_SPLITS)[0], Cut()).frame],
        "profiles": [fmp.profile_frame([{"symbol": "AAPL", "companyName": "Apple", "cik": "0000320193",
                                         "cusip": "037833100", "exchange": "NASDAQ"}], pd.Timestamp.now(tz="UTC")),
                     equibles.profile_frame({"ticker": "AAPL", "companyName": "Apple", "cik": "320193",
                                             "exchange": "XNAS"}, pd.Timestamp.now(tz="UTC"))],
    }
    for name, fs in frames.items():
        for f in fs:
            assert not schema.validate(name, f), (name, schema.validate(name, f))
