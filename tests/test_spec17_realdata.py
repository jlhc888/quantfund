"""SPEC-17 §17.1 real-data prerequisites: security master v2, CUSIP map, delisting-aware prices, survivorship stamp."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from quantfund.backtest.engine import BacktestConfig, run_backtest
from quantfund.data.adapters import CSVUniverseFetcher, survivorship_safe
from quantfund.data.adapters.base import conformance, reproduce, run
from quantfund.data.adapters.openfigi import (
    OpenFIGIClient,
    cusip_check_digit,
    cusip_rows,
    parse_response,
    valid_cusip,
)
from quantfund.data.secmaster_build import assemble, edgar_company, from_edgar, from_vendor
from quantfund.data.store import ParquetStore
from quantfund.data.universe import pit_universe
from quantfund.research.ledger import Ledger, Trial
from quantfund.research.lifecycle import CandidateSet, Lifecycle, LifecycleError, Prereg

SEC = pd.DataFrame([
    # a dead company A traded as ABC; its ticker was later reused by company B
    {"symbol": "ABC1", "exch_ticker": "ABC", "cik": "111", "name": "Alpha Corp", "first_date": "2010-01-04",
     "last_date": "2015-06-30", "delist_reason": "bankruptcy", "delist_return": "-0.5"},
    {"symbol": "ABC", "exch_ticker": "ABC", "cik": "222", "name": "Beta Inc", "first_date": "2016-03-01",
     "last_date": None, "delist_reason": None, "delist_return": None},
    {"symbol": "XYZ", "exch_ticker": "XYZ", "cik": "333", "name": "Xyz Ltd", "first_date": "2010-01-04",
     "last_date": None, "delist_reason": None, "delist_return": None},
])
HIST = pd.DataFrame([{"symbol": "XYZ", "exch_ticker": "OLDX", "valid_from": "2010-01-04", "valid_to": "2013-01-02"},
                     {"symbol": "XYZ", "exch_ticker": "XYZ", "valid_from": "2013-01-02", "valid_to": ""}])


@pytest.fixture
def sm():
    return assemble(from_vendor(SEC, HIST), today="2026-11-27")[0]


# ------------------------------------------------------------------ security master v2
def test_ac_17_1_1_reused_ticker_resolves_by_date(sm):
    assert sm.resolve("exch_ticker", "ABC", "2014-05-01") == "CIK0000000111"
    assert sm.resolve("exch_ticker", "ABC", "2015-12-01") is None  # dead and not yet reused
    assert sm.resolve("exch_ticker", "ABC", "2017-01-03") == "CIK0000000222"
    assert sm.resolve("ticker", "ABC1", "2014-05-01") == "CIK0000000111"  # panel symbols are unique for all time
    assert sm.resolve("ticker", "ABC1", "2016-05-01") is None
    assert sm.resolve("exch_ticker", "OLDX", "2012-06-01") == sm.resolve("exch_ticker", "XYZ", "2014-06-01")
    assert sm.resolve("exch_ticker", "OLDX", "2014-06-01") is None


def test_edgar_cross_check_agrees_or_reports():
    vendor = from_vendor(SEC, HIST)
    agree = from_edgar({"0": {"cik_str": 222, "ticker": "abc", "title": "Beta"}}, today="2026-11-27")
    _, issues = assemble(vendor, agree, today="2026-11-27")
    assert issues == []
    clash = from_edgar({"0": {"cik_str": 999, "ticker": "XYZ", "title": "Other"}}, today="2026-11-27")
    _, issues = assemble(vendor, clash, today="2026-11-27")
    assert issues and issues[0][0] == "ticker_conflict" and "XYZ" in issues[0][1]
    extra = from_edgar({"0": {"cik_str": 444, "ticker": "NEW", "title": "New"}}, today="2026-11-27")
    sm2, _ = assemble(vendor, extra, today="2026-11-27")
    assert sm2.resolve("exch_ticker", "NEW", "2026-11-27") == "CIK0000000444"


def test_edgar_ticker_starts_after_last_rename():
    subs = {"cik": "444", "name": "New Name Inc", "tickers": ["NEW"],
            "formerNames": [{"name": "Old Name Inc", "from": "2005-01-01T00:00:00.000Z", "to": "2019-04-30T00:00:00.000Z"}],
            "filings": {"recent": {"filingDate": ["2020-01-10", "2008-03-01"], "form": ["10-K", "10-K"]}}}
    info = edgar_company(subs)
    assert info["first_filing"] == pd.Timestamp("2008-03-01") and info["last_rename"] == pd.Timestamp("2019-04-30")
    sm = assemble(from_vendor(SEC.iloc[:0]), from_edgar({"0": {"cik_str": 444, "ticker": "NEW"}}, {"444": subs},
                                                      today="2026-11-27"))[0]
    assert sm.resolve("exch_ticker", "NEW", "2018-01-02") is None  # history before the rename is not attached
    assert sm.resolve("exch_ticker", "NEW", "2020-01-02") == "CIK0000000444"
    assert sm.resolve("cik", "444", "2009-01-02") == "CIK0000000444"


# ------------------------------------------------------------------ CUSIP map
def test_cusip_check_digit():
    assert valid_cusip("037833100") and valid_cusip("594918104") and valid_cusip("02079K305")
    assert not valid_cusip("037833101") and not valid_cusip("03783310") and not valid_cusip("0378331OO")


def _figi_transport(calls, status_seq=None):
    seq = list(status_seq or [])

    def t(url, headers, body):
        jobs = json.loads(body)
        calls.append(jobs)
        if seq:
            st = seq.pop(0)
            if st != 200:
                return st, {"ratelimit-reset": "0"}, b"slow down"
        out = []
        for j in jobs:
            if j["idValue"] == "594918104":
                out.append({"warning": "No identifier found."})
            else:
                out.append({"data": [{"figi": "BBG000PREF", "ticker": "AAPL", "securityType": "Preferred",
                                      "exchCode": "US"},
                                     {"figi": "BBG000B9XRY4", "ticker": "AAPL", "securityType": "Common Stock",
                                      "exchCode": "US", "name": "APPLE INC", "compositeFIGI": "BBG000B9XRY4"}]})
        return 200, {}, json.dumps(out).encode()
    return t


def test_openfigi_batches_retries_archives_and_reports(tmp_path):
    """AC-17.1.4: a bad check digit never reaches OpenFIGI; unmapped CUSIPs are reported, never guessed."""
    calls, sleeps = [], []
    base = [f"{i:08d}" for i in range(15)]
    good = ["037833100"] * 3 + ["594918104"] + [b + str(cusip_check_digit(b)) for b in base]
    cl = OpenFIGIClient(api_key="", transport=_figi_transport(calls, [429]), cache_dir=tmp_path, sleep=sleeps.append)
    mapped, unmapped = cl.map_cusips(good + ["037833101"])
    assert all(len(c) <= 10 for c in calls)  # keyless batch limit
    assert mapped.set_index("cusip").loc["037833100", "figi"] == "BBG000B9XRY4"  # common stock preferred
    reasons = unmapped.set_index("cusip")["reason"].to_dict()
    assert reasons == {"037833101": "bad_check_digit", "594918104": "not_found"}
    assert len(list(tmp_path.glob("*.response.json"))) == 2 and sleeps  # archived; waited on 429 and rate limit


def test_cusip_rows_use_the_ticker_holder_when_last_seen(sm):
    mapping = pd.DataFrame(parse_response(["000000AA1", "000000BB2"], [
        {"data": [{"figi": "F1", "ticker": "ABC", "securityType": "Common Stock"}]},
        {"data": [{"figi": "F2", "ticker": "ABC", "securityType": "Common Stock"}]}])[0])
    obs = pd.DataFrame({"cusip": ["000000AA1", "000000BB2", "000000CC3"],
                        "first_seen": pd.to_datetime(["2011-03-31", "2016-06-30", "2017-03-31"]),
                        "last_seen": pd.to_datetime(["2015-03-31", "2026-06-30", "2018-03-31"])})
    rows, issues = cusip_rows(mapping, obs, sm)
    ents = rows[rows["id_type"] == "cusip"].set_index("id_value")["entity"].to_dict()
    assert ents == {"000000AA1": "CIK0000000111", "000000BB2": "CIK0000000222"}
    assert ("cusip_unmapped", "000000CC3") in issues


# ------------------------------------------------------------------ delisting-aware prices
def _vendor_dir(tmp_path):
    d = tmp_path / "vendor"
    (d / "prices").mkdir(parents=True)
    sec = SEC.copy()
    sec.loc[0, "first_date"], sec.loc[0, "last_date"] = "2020-01-02", "2020-03-31"
    sec.loc[1, "first_date"], sec.loc[2, "first_date"] = "2020-05-01", "2020-01-02"  # B reuses ABC after A died
    sec.to_csv(d / "securities.csv", index=False)
    HIST.assign(valid_from=["2020-01-02", "2020-02-03"], valid_to=["2020-02-03", ""]).to_csv(
        d / "ticker_history.csv", index=False)
    dates = pd.bdate_range("2020-01-02", "2020-06-30")
    for s, start, end in (("ABC1", "2020-01-02", "2020-03-31"), ("ABC", "2020-05-01", None), ("XYZ", "2020-01-02", None)):
        dd = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end or dates[-1]))]
        px = 20 + np.arange(len(dd)) * 0.01
        pd.DataFrame({"date": dd.strftime("%Y-%m-%d"), "open": px, "high": px + 0.2, "low": px - 0.2, "close": px,
                      "adj_close": px, "volume": 1e6}).to_csv(d / "prices" / f"{s}.csv", index=False)
    return d


def test_csv_universe_fetcher_is_pure_reproducible_and_carries_delistings(tmp_path):
    """AC-17.1.3 (first half): the delisting-aware fetcher is pure and reproducible from its raw archive."""
    d = _vendor_dir(tmp_path)
    f = CSVUniverseFetcher(d)
    params = {"symbols": [], "start": "2020-01-02", "end": "2020-06-30"}
    raw = f.extract(f.transform_query(params), {})
    conformance(f, raw, params)
    st = ParquetStore(tmp_path / "store")
    p = run(f, params, store=st, name="prices", now=datetime(2026, 11, 27, tzinfo=UTC))
    assert set(p.symbols) == {"ABC1", "ABC", "XYZ"}
    assert p.delistings.loc["ABC1", "delist_return"] == -0.5
    assert p.secmaster.resolve("exch_ticker", "OLDX", "2020-01-15") == "CIK0000000333"
    ok, msg = reproduce(st, "prices", CSVUniverseFetcher(tmp_path / "elsewhere"))
    assert ok, msg
    early = p.as_of(pd.Timestamp("2020-03-15", tz="UTC"))
    assert len(early.delistings) == 0  # the delisting is not known before it happens
    assert "ABC1" in p.as_of(pd.Timestamp("2020-04-15", tz="UTC")).delistings.index


def test_delisting_return_is_applied(tmp_path):
    """AC-17.1.3 (second half): a −50% delisting return costs exactly half the position's last-close value."""
    p = run(CSVUniverseFetcher(_vendor_dir(tmp_path)), {"symbols": [], "start": "2020-01-02", "end": "2020-06-30"},
            now=datetime(2026, 11, 27, tzinfo=UTC))
    tg = pd.DataFrame(0.0, index=p.dates, columns=["ABC1", "XYZ"])
    tg.loc[:"2020-01-03", "ABC1"] = 0.5
    tg.loc[tg.index > pd.Timestamp("2020-01-03")] = np.nan  # decide once, then hold
    base = run_backtest(p, tg, BacktestConfig(max_participation=None))
    hit = run_backtest(p, tg, BacktestConfig(max_participation=None, delist_returns={"ABC1": -0.5}))
    last_close = p.field("close").loc["2020-03-31", "ABC1"]
    shares = base.positions.loc["2020-03-31", "ABC1"]
    assert shares > 0
    loss = base.equity.iloc[-1] - hit.equity.iloc[-1]
    assert loss == pytest.approx(0.5 * shares * last_close, rel=1e-9)


def test_survivorship_safe_sources():
    assert survivorship_safe("synthetic") and survivorship_safe("csv_universe")
    assert not survivorship_safe("csv") and not survivorship_safe("yfinance")


def test_pit_universe_requires_a_live_entity(tmp_path):
    d = _vendor_dir(tmp_path)
    p = run(CSVUniverseFetcher(d), {"symbols": [], "start": "2020-01-02", "end": "2020-06-30"},
            now=datetime(2026, 11, 27, tzinfo=UTC))
    u = pit_universe(p, min_history=5, min_adv=0, min_price=0)
    assert u.loc["2020-03-02", "ABC1"] and not u.loc["2020-05-01", "ABC1"]
    sec = pd.read_csv(d / "securities.csv", dtype=str)
    p.secmaster = assemble(from_vendor(sec[sec.symbol != "XYZ"]), today="2026-11-27")[0]
    assert not pit_universe(p, min_history=5, min_adv=0, min_price=0)["XYZ"].any()


# ------------------------------------------------------------------ survivorship stamp
def test_ac_17_1_2_lock_refuses_survivorship_unsafe(tmp_path):
    pre = Prereg(family="fam", hypothesis="h", mechanism="m", dev_window=(date(2012, 1, 1), date(2019, 12, 31)),
                 holdout_window=(date(2020, 1, 1), date(2021, 12, 31)), candidate_grid={"lookback": [126, 252]})
    L = Ledger(tmp_path / "ledger.jsonl")
    idx = pd.bdate_range("2015-01-01", periods=300)
    ids = [L.record(Trial(family="fam", hypothesis="h", config={"params": {"lookback": lb}}, metrics={"sharpe": s},
                          eval_window=("2015-01-01", "2019-12-31"), prereg_hash=pre.hash(), data_hash="D",
                          survivorship_unsafe=unsafe),
                    returns=pd.Series(np.random.default_rng(lb).normal(0, 0.01, 300), idx))
           for lb, s, unsafe in ((126, 0.4, False), (252, 0.9, True))]
    with pytest.raises(LifecycleError, match="survivorship"):
        CandidateSet.create(L, ids, pre)
    lc = Lifecycle(tmp_path / "lc", L, code_rev=lambda: "r", dirty=lambda: False)
    cs = CandidateSet(set_id="x", family="fam", trial_ids=tuple(ids), protocol_hash="p",
                      comparable_fields=frozenset({"params"}), prereg_hash=pre.hash())
    with pytest.raises(LifecycleError, match="survivorship"):
        lc.lock(cs, pre)
    assert L.get(ids[1])["survivorship_unsafe"] is True and L.get(ids[0])["survivorship_unsafe"] is False
