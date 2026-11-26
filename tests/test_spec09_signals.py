"""SPEC-09 §09.6-§09.8: fundamentals (XBRL), insiders (Form 4), 13F — parsing, timing, planted-signal recovery."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from quantfund.core.config import DataConfig, FundConfig
from quantfund.data.adapters.sec import EdgarClient, RateLimiter
from quantfund.data.edgar_ingest import fetch_13f, fetch_form4, fetch_fundamentals, store_append_only
from quantfund.data.facts import FactTable
from quantfund.data.fundamentals import facts_from_companyfacts, standalone_quarters, ttm
from quantfund.data.holdings13f import breadth_and_crowding, parse_13f_table
from quantfund.data.insiders import insider_buying, parse_form4, to_facts
from quantfund.data.store import ParquetStore
from quantfund.labels import forward_open_returns
from quantfund.pipeline import load_panel
from quantfund.research.ic import ic_series, ic_summary
from quantfund.signals import get_strategy

ET = "America/New_York"


def et(s):
    return pd.Timestamp(s).tz_localize(ET).tz_convert("UTC")


# ------------------------------------------------------------------ fixtures
def _e(start, end, val, accn, form, filed):
    d = {"end": end, "val": val, "accn": accn, "form": form, "filed": filed}
    if start:
        d["start"] = start
    return d


COMPANYFACTS = {"cik": 320193, "facts": {
    "us-gaap": {
        "Revenues": {"units": {"USD": [
            _e("2023-01-01", "2023-03-31", 100.0, "A-Q1", "10-Q", "2023-05-05"),
            _e("2023-04-01", "2023-06-30", 110.0, "A-Q2", "10-Q", "2023-08-04"),
            _e("2023-07-01", "2023-09-30", 120.0, "A-Q3", "10-Q", "2023-11-03"),
            _e("2023-01-01", "2023-12-31", 470.0, "A-K", "10-K", "2024-02-28"),
            _e("2023-01-01", "2023-12-31", 450.0, "A-KA", "10-K/A", "2024-05-10"),
            _e("2022-01-01", "2022-12-31", 400.0, "A-K", "10-K", "2024-02-28")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            _e("2023-01-01", "2023-03-31", 99.0, "A-Q1", "10-Q", "2023-05-05")]}},  # lower priority: dropped
        "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
            _e("2023-01-01", "2023-03-31", 20.0, "A-Q1", "10-Q", "2023-05-05"),
            _e("2023-01-01", "2023-06-30", 45.0, "A-Q2", "10-Q", "2023-08-04"),
            _e("2023-01-01", "2023-09-30", 75.0, "A-Q3", "10-Q", "2023-11-03"),
            _e("2023-01-01", "2023-12-31", 110.0, "A-K", "10-K", "2024-02-28")]}},
        "Assets": {"units": {"USD": [_e(None, "2023-12-31", 5000.0, "A-K", "10-K", "2024-02-28")]}},
        "SomethingExotic": {"units": {"USD": [_e(None, "2023-12-31", 1.0, "A-K", "10-K", "2024-02-28")]}}},
}}
ACCEPT = {"A-Q1": et("2023-05-04 18:01"), "A-Q2": et("2023-08-03 16:31"), "A-Q3": et("2023-11-02 16:30"),
          "A-K": et("2024-02-27 16:10"), "A-KA": None}


def _ft():
    ft, unmapped = facts_from_companyfacts(COMPANYFACTS, {"320193": "E1"}, ACCEPT)
    return ft, unmapped


FORM4 = b"""<?xml version="1.0"?>
<ownershipDocument>
 <issuer><issuerCik>0000320193</issuerCik><issuerTradingSymbol>AAA</issuerTradingSymbol></issuer>
 <reportingOwner><reportingOwnerId><rptOwnerCik>0001234567</rptOwnerCik><rptOwnerName>Doe</rptOwnerName>
 </reportingOwnerId></reportingOwner>
 <nonDerivativeTable>
  %s
 </nonDerivativeTable>
 <footnotes><footnote id="F1">Purchased pursuant to a Rule 10b5-1 trading plan adopted on May 1.</footnote>
 </footnotes>
</ownershipDocument>"""


def _tx(code, shares, price, ad, date="2024-03-04", fn=""):
    return (f"<nonDerivativeTransaction><securityTitle><value>Common</value></securityTitle>"
            f"<transactionDate><value>{date}</value></transactionDate>"
            f"<transactionCoding><transactionFormType>4</transactionFormType><transactionCode>{code}</transactionCode>"
            f"</transactionCoding><transactionAmounts><transactionShares><value>{shares}</value></transactionShares>"
            f"<transactionPricePerShare><value>{price}</value>{fn}</transactionPricePerShare>"
            f"<transactionAcquiredDisposedCode><value>{ad}</value></transactionAcquiredDisposedCode>"
            f"</transactionAmounts></nonDerivativeTransaction>")


FORM4_XML = FORM4 % "".join([
    _tx("P", 1000, 150, "A"), _tx("P", 500, 151, "A", fn='<footnoteId id="F1"/>'), _tx("A", 2000, 0, "A"),
    _tx("M", 3000, 50, "A"), _tx("F", 800, 152, "D"), _tx("P", 100, 15200, "A")]).encode()

F13 = """<?xml version="1.0"?>
<informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
 <infoTable><nameOfIssuer>AAA</nameOfIssuer><cusip>037833100</cusip><value>{v1}</value>
  <shrsOrPrnAmt><sshPrnamt>1000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable>
 <infoTable><nameOfIssuer>AAA</nameOfIssuer><cusip>037833100</cusip><value>{v2}</value>
  <shrsOrPrnAmt><sshPrnamt>200</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt><putCall>Put</putCall></infoTable>
 <infoTable><nameOfIssuer>BBB</nameOfIssuer><cusip>594918104</cusip><value>{v3}</value>
  <shrsOrPrnAmt><sshPrnamt>500</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable>
</informationTable>"""


# ------------------------------------------------------------------ 09.6 fundamentals
def test_companyfacts_mapping_priority_and_unmapped():
    ft, unmapped = _ft()
    assert "us-gaap:SomethingExotic" in unmapped
    q1 = ft.df[(ft.df["field"] == "fund:revenue") & (ft.df["doc_id"] == "A-Q1")]
    assert q1["value"].tolist() == [100.0]  # Revenues outranks RevenueFromContract... for the same period
    kA = ft.df[ft.df["doc_id"] == "A-KA"].iloc[0]
    assert kA["available_at"] == et("2024-05-10 17:30")  # no acceptance: filing date 17:30 ET
    assert (ft.df["available_at"] >= ft.df["doc_time"].fillna(pd.Timestamp.min.tz_localize("UTC"))).all()


def test_q4_and_ytd_quarters_derived_only_when_public():
    ft, _ = _ft()
    before = standalone_quarters(ft, et("2024-02-27 16:00"), "fund:revenue")
    assert pd.Timestamp("2023-12-31") not in set(before["period_end"])  # FY not public yet: no Q4
    after = standalone_quarters(ft, et("2024-02-28 09:00"), "fund:revenue")
    q4 = after[after["period_end"] == pd.Timestamp("2023-12-31")].iloc[0]
    assert q4["derived"] and q4["value"] == pytest.approx(470 - 330)
    cfo = standalone_quarters(ft, et("2024-03-01"), "fund:cfo").set_index("period_end")["value"]
    assert cfo.tolist() == pytest.approx([20, 25, 30, 35])  # Q2..Q4 from year-to-date cash flow


def test_ac_09_6_1_ttm_uses_original_until_amendment():
    ft, _ = _ft()
    w = ttm(ft, "fund:revenue", pd.bdate_range("2024-02-26", "2024-05-15"))["E1"]
    assert np.isnan(w.loc["2024-02-26"])
    assert w.loc["2024-02-28"] == pytest.approx(470) and w.loc["2024-05-10"] == pytest.approx(470)
    assert w.loc["2024-05-13"] == pytest.approx(450)  # 10-K/A known only after its filing date


def test_ac_09_6_2_no_value_before_inputs_are_public():
    ft, _ = _ft()
    w = ttm(ft, "fund:revenue", pd.bdate_range("2023-01-02", "2024-06-28"))["E1"]
    first = w.first_valid_index()
    assert first >= pd.Timestamp("2024-02-27")  # four quarters exist only once the 10-K is public


# ------------------------------------------------------------------ 09.7 Form 4
def test_form4_parse_plan_repair_and_timing():
    tx = parse_form4(FORM4_XML, "F4-1", et("2024-03-05 17:02"), "2024-03-05", {"320193": "E1"},
                     day_range=lambda e, d: (149.0, 153.0))
    assert tx["code"].tolist() == ["P", "P", "A", "M", "F", "P"]
    assert tx["plan"].tolist() == [False, True, False, False, False, False]
    last = tx.iloc[-1]
    assert last["repaired"] and last["price"] == pytest.approx(152) and last["raw_price"] == 15200
    assert (tx["available_at"] >= et("2024-03-05 17:02")).all()  # AC-09.7.1: never the trade date
    assert (tx["date"] == pd.Timestamp("2024-03-04")).all()
    assert len(to_facts(tx)) == 6


def test_ac_09_7_2_only_open_market_purchases_count():
    tx = parse_form4(FORM4_XML, "F4-1", et("2024-03-05 17:02"), "2024-03-05", {"320193": "E1"},
                     day_range=lambda e, d: (149.0, 153.0))
    dates = pd.bdate_range("2024-03-01", "2024-03-12")
    buyers, dollars = insider_buying(tx, dates)
    assert buyers.loc["2024-03-05", "E1"] == 0  # accepted after that day's decision time
    assert buyers.loc["2024-03-06", "E1"] == 1  # one owner, counted once
    assert dollars.loc["2024-03-06", "E1"] == pytest.approx(1000 * 150 + 100 * 152)  # plan + A/M/F excluded
    noise = tx[tx["code"].isin(["A", "M", "F"])]
    assert insider_buying(noise, dates)[1].to_numpy().sum() == 0


# ------------------------------------------------------------------ 09.8 13F
def test_ac_09_8_2_and_3_put_call_rows_and_thousands():
    k = parse_13f_table(F13.format(v1=150, v2=4, v3=200).encode(), "1067983", "13F-1", "2022-12-31",
                        et("2023-02-14 16:00"))
    assert k["units_fixed"].all() and k.loc[k["put_call"] == "", "value"].iloc[0] == 150_000  # $ thousands fixed
    assert set(zip(k["cusip"], k["put_call"], strict=True)) == {("037833100", ""), ("037833100", "PUT"),
                                                               ("594918104", "")}
    d = parse_13f_table(F13.format(v1=150_000, v2=4_000, v3=200_000).encode(), "1067983", "13F-2", "2023-12-31",
                        et("2024-02-14 16:00"))
    assert not d["units_fixed"].any()


def test_ac_09_8_1_invisible_before_acceptance():
    acc = pd.Timestamp("2023-12-31") + pd.Timedelta(days=44)
    h = parse_13f_table(F13.format(v1=150_000, v2=4_000, v3=200_000).encode(), "1067983", "13F-2", "2023-12-31",
                        acc.tz_localize(ET).tz_convert("UTC") + pd.Timedelta(hours=10))
    dates = pd.bdate_range("2024-02-05", "2024-02-20")
    b, c, n = breadth_and_crowding(h, {"037833100": "E1", "594918104": "E2"}, dates)
    assert n.loc[:"2024-02-12"].max() == 0 and b.loc[:"2024-02-12"].to_numpy().sum() == 0
    assert b.loc["2024-02-13", "E1"] == 1.0 and c.loc["2024-02-13"].sum() == pytest.approx(1.0)


# ------------------------------------------------------------------ planted signals end to end
@pytest.fixture(scope="module")
def syn():
    return load_panel(FundConfig(data=DataConfig(start="2013-01-01", end="2019-12-31", synthetic_assets=30,
                                                 facts="synthetic")))


@pytest.mark.parametrize("name", ["gross_profitability", "insider_net_buy", "ownership_breadth"])
def test_planted_signals_recovered(syn, name):
    fwd = forward_open_returns(syn.field("open", adjusted=True), 21)
    s = get_strategy(name)(syn, {"benchmark": "BENCH"})
    summ = ic_summary(ic_series(s, fwd), 21)
    assert summ["mean"] > 0.01 and summ["t_hac"] > 1.5, summ


def test_dating_at_period_end_is_measurable_lookahead(syn):
    """The counter-example SPEC-09 forbids: dating facts at the period end instead of the filing acceptance
    inflates the signal. The correct pipeline must look WEAKER than the leaky one."""
    from quantfund.data.synthetic_facts import FactBundle

    fwd = forward_open_returns(syn.field("open", adjusted=True), 21)
    good = ic_series(get_strategy("gross_profitability")(syn, {"benchmark": "BENCH"}), fwd).mean()
    leaky_df = syn.facts["fundamentals"].df.copy()
    leaky_df["available_at"] = (leaky_df["period_end"] + pd.Timedelta(hours=21)).dt.tz_localize("UTC")
    leaky_df["doc_time"] = pd.NaT
    syn2 = syn.between()
    syn2.facts = FactBundle(syn.facts, fundamentals=FactTable(leaky_df))
    bad = ic_series(get_strategy("gross_profitability")(syn2, {"benchmark": "BENCH"}), fwd).mean()
    assert bad > good * 1.1, (good, bad)


# ------------------------------------------------------------------ EDGAR ingestion (recorded responses)
class FakeSEC:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, url, headers):
        self.calls.append(url)
        hits = sorted((k for k in self.routes if url.endswith(k)), key=len, reverse=True)  # most specific route
        if not hits:
            return 404, {}, b""
        v = self.routes[hits[0]]
        return 200, {}, v if isinstance(v, bytes) else json.dumps(v).encode()


def _client(routes, tmp_path):
    return EdgarClient("Test Org ops@example.org", transport=FakeSEC(routes), cache_dir=tmp_path / "raw",
                       limiter=RateLimiter(8, clock=lambda: 0.0, sleep=lambda s: None), sleep=lambda s: None)


def test_edgar_ingest_end_to_end_and_append_only(tmp_path):
    sub = {"cik": "320193", "filings": {"recent": {
        "accessionNumber": ["A-Q1", "A-K", "0000320193-24-000050", "0001067983-24-000010"],
        "form": ["10-Q", "10-K", "4", "13F-HR"], "filingDate": ["2023-05-05", "2024-02-28", "2024-03-05", "2024-02-14"],
        "reportDate": ["2023-03-31", "2023-12-31", "2024-03-04", "2023-12-31"],
        "acceptanceDateTime": ["2023-05-04T18:01:00.000Z", "2024-02-27T16:10:00.000Z", "2024-03-05T17:02:00.000Z",
                               "2024-02-14T16:00:00.000Z"],
        "primaryDocument": ["q1.htm", "k.htm", "xslF345X05/wf-form4.xml", "primary_doc.xml"]}}}
    routes = {"CIK0000320193.json": sub, "companyfacts/CIK0000320193.json": COMPANYFACTS,
              "000032019324000050/wf-form4.xml": FORM4_XML,
              "000106798324000010/index.json": {"directory": {"item": [{"name": "primary_doc.xml"},
                                                                       {"name": "infotable.xml"}]}},
              "000106798324000010/infotable.xml": F13.format(v1=150_000, v2=4_000, v3=200_000).encode()}
    c = _client(routes, tmp_path)
    ft = fetch_fundamentals(c, ["320193"])
    assert len(ft) > 5 and ft.df["entity"].iloc[0] == "CIK0000320193"
    assert ft.df.loc[ft.df["doc_id"] == "A-K", "doc_time"].iloc[0] == et("2024-02-27 16:10")
    tx = fetch_form4(c, "320193")
    assert len(tx) == 6 and tx["doc_id"].iloc[0] == "0000320193-24-000050"
    h = fetch_13f(c, "320193")
    assert len(h) == 3 and not h["units_fixed"].any()
    assert len(list((tmp_path / "raw").glob("*.bin"))) >= 4  # every response archived verbatim
    st = ParquetStore(tmp_path / "store")
    assert store_append_only(st, "fundamentals", ft) == 1
    assert store_append_only(st, "fundamentals", ft) == 2  # idempotent re-ingest
    tampered = ft.df.copy()
    tampered.loc[tampered.index[0], "value"] += 1
    with pytest.raises(ValueError):
        store_append_only(st, "fundamentals", FactTable(tampered))
