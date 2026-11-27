"""SPEC-09 point-in-time facts, security master, reference data, fetchers, EDGAR timing, redundancy checks."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quantfund.core.config import DataConfig, FundConfig
from quantfund.data import SyntheticConfig, generate_panel
from quantfund.data.adapters import CSVFetcher, CSVUniverseFetcher, YFinanceFetcher
from quantfund.data.adapters.base import REGISTRY, conformance, reproduce, run
from quantfund.data.adapters.sec import (
    EdgarClient,
    EdgarError,
    RateLimiter,
    filing_available_at,
    filings_frame,
    first_decision_close,
    parse_acceptance,
)
from quantfund.data.facts import FactTable, FactTableError, append_only_issues
from quantfund.data.panel import Panel
from quantfund.data.reference import ReferenceData, market_cap, reference_gate
from quantfund.data.secmaster import SecurityMaster, SecurityMasterError
from quantfund.data.store import ParquetStore
from quantfund.data.validate import Severity, canary_check, cross_source_check, validate_panel
from quantfund.execution.broker import PaperBroker
from quantfund.live import run_daily
from quantfund.risk.limits import RiskLimits

ET = "America/New_York"


def et(s: str) -> pd.Timestamp:
    return pd.Timestamp(s).tz_localize(ET).tz_convert("UTC")


def fact(value, available, doc, rank=0, period_end="2023-12-31", entity="E1", field="us-gaap:Revenues", **kw):
    return dict(entity=entity, field=field, period_start=pd.Timestamp("2023-01-01"), period_end=pd.Timestamp(period_end),
                value=value, unit="USD", dims="", source="sec", doc_id=doc, source_rank=rank,
                available_at=et(available), doc_time=et(available), **kw)


# ------------------------------------------------------------------ 09.1 FactTable
fact_rows = st.lists(st.tuples(st.integers(0, 3), st.integers(0, 400), st.floats(-1e6, 1e6, allow_nan=False),
                               st.integers(0, 2)), min_size=1, max_size=40)


@settings(max_examples=60, deadline=None)
@given(fact_rows, st.integers(0, 420))
def test_ac_09_1_1_as_of_never_returns_future_rows(rows, t_days):
    base = pd.Timestamp("2020-01-01", tz="UTC")
    df = pd.DataFrame([dict(entity=f"E{e}", field="f", period_end=pd.Timestamp("2019-12-31"), value=v, source="x",
                            doc_id=f"d{i}", source_rank=r, available_at=base + pd.Timedelta(days=d))
                       for i, (e, d, v, r) in enumerate(rows)])
    ft = FactTable(df)
    t = base + pd.Timedelta(days=t_days)
    assert (ft.as_of(t).df["available_at"] <= t).all()
    assert len(ft.as_of(t)) == int((df["available_at"] <= t).sum())


def test_ac_09_1_2_restatement_applies_only_from_its_own_acceptance():
    ft = FactTable(pd.DataFrame([fact(100.0, "2024-02-01 16:30", "0001-24-000001"),
                                 fact(90.0, "2024-05-01 17:00", "0001-24-000009")]))  # 10-K/A
    assert ft.latest("2024-01-31").empty
    assert ft.latest(et("2024-02-01 16:30")).iloc[0]["value"] == 100.0
    assert ft.latest(et("2024-05-01 16:59")).iloc[0]["value"] == 100.0
    assert ft.latest(et("2024-05-01 17:00")).iloc[0]["value"] == 90.0
    w = ft.to_wide("us-gaap:Revenues", pd.bdate_range("2024-01-30", "2024-05-03"))
    assert w.loc["2024-01-31", "E1"] != w.loc["2024-01-31", "E1"]  # NaN before the original
    assert np.isnan(w.loc["2024-02-01", "E1"])  # accepted 16:30, after that day's decision time (close + 15m)
    assert w.loc["2024-02-02", "E1"] == 100.0 and w.loc["2024-05-01", "E1"] == 100.0
    assert w.loc["2024-05-02", "E1"] == 90.0


def test_ac_09_1_3_8k_then_10q():
    ft = FactTable(pd.DataFrame([fact(101.0, "2024-01-25 08:00", "8K-1", rank=1),
                                 fact(100.0, "2024-02-05 16:10", "10Q-1", rank=0),
                                 fact(102.0, "2024-03-01 08:00", "8K-2", rank=1)]))  # later, less authoritative
    assert ft.latest(et("2024-02-01")).iloc[0]["value"] == 101.0
    assert ft.latest(et("2024-02-06")).iloc[0]["value"] == 100.0
    assert ft.latest(et("2024-03-02")).iloc[0]["value"] == 100.0  # the audited value is not displaced by an 8-K


def test_ac_09_1_4_to_wide_is_causal():
    rng = np.random.default_rng(0)
    rows = [fact(float(rng.normal()), str(pd.Timestamp("2023-01-02") + pd.Timedelta(days=int(d), hours=10)),
                 f"d{i}", rank=int(rng.integers(0, 2)), period_end=str(pd.Timestamp("2022-12-31") +
                 pd.Timedelta(days=90 * int(rng.integers(0, 4)))), entity=f"E{int(rng.integers(0, 3))}")
            for i, d in enumerate(rng.integers(0, 300, 60))]
    dates = pd.bdate_range("2023-01-02", "2023-12-29")
    full = FactTable(pd.DataFrame(rows)).to_wide("us-gaap:Revenues", dates)
    t = dates[120]
    cut = pd.Timestamp(t.date()).tz_localize(ET) + pd.Timedelta(hours=16, minutes=15)
    future = [r for r in rows if r["available_at"] > cut]
    tampered = [r for r in rows if r["available_at"] <= cut] + [{**r, "value": r["value"] * 7 + 3} for r in future]
    alt = FactTable(pd.DataFrame(tampered).sample(frac=1, random_state=1)).to_wide("us-gaap:Revenues", dates)
    pd.testing.assert_series_equal(full.loc[:t].stack(), alt.loc[:t].stack())


def test_ac_09_1_5_parquet_roundtrip_and_append_only(tmp_path):
    ft = FactTable(pd.DataFrame([fact(100.0, "2024-02-01 16:30", "A"), fact(5.0, "2024-02-01 16:30", "A",
                                                                            field="us-gaap:EPS")]))
    store = ParquetStore(tmp_path)
    v = ft.write(store, "facts", {"parser_version": 1})
    back = FactTable.read(store, "facts", v)
    pd.testing.assert_frame_equal(back.df, ft.df)
    assert store.meta("facts", v)["contract"] == "C5"
    ft2 = ft.append(pd.DataFrame([fact(90.0, "2024-05-01 17:00", "B")]))
    assert len(ft2) == 3 and not append_only_issues(ft, ft2)
    assert len(ft2.append(ft)) == 3  # re-ingesting identical rows is idempotent
    with pytest.raises(FactTableError):
        ft.append(pd.DataFrame([fact(95.0, "2024-02-01 16:30", "A")]))  # same doc, different value
    with pytest.raises(FactTableError):
        FactTable(pd.DataFrame([fact(1.0, "2024-01-01", "A"), fact(2.0, "2024-01-01", "A")]))


# ------------------------------------------------------------------ 09.2 security master
def _sm():
    return SecurityMaster(pd.DataFrame([
        ("E1", "ticker", "ABC", "2010-01-01", "2015-06-01"), ("E2", "ticker", "ABC", "2016-01-04", None),
        ("E1", "cik", "320193", "2010-01-01", None), ("E1", "ticker", "ABCD", "2015-06-01", "2018-01-01")],
        columns=["entity", "id_type", "id_value", "valid_from", "valid_to"]))


def test_ac_09_2_1_reused_ticker():
    sm = _sm()
    assert sm.resolve("ticker", "ABC", "2014-03-03") == "E1"
    assert sm.resolve("ticker", "ABC", "2017-03-03") == "E2"
    assert sm.ids("E1", "ticker", "2016-03-03") == ["ABCD"]
    s = sm.resolve_many("ticker", pd.Series(["ABC", "ABC", "ABC"]), pd.Series(pd.to_datetime(
        ["2014-03-03", "2015-09-01", "2017-03-03"])))
    assert s.tolist() == ["E1", None, "E2"]


def test_ac_09_2_2_no_nearest_match():
    assert _sm().resolve("ticker", "ABC", "2015-09-01") is None  # gap between the two holders
    assert _sm().resolve("ticker", "ABC", "2009-12-31") is None


def test_ac_09_2_3_overlaps_rejected():
    with pytest.raises(SecurityMasterError, match="overlap"):
        SecurityMaster(pd.DataFrame([("E1", "ticker", "X", "2010-01-01", "2016-01-01"),
                                     ("E2", "ticker", "X", "2015-01-01", None)],
                                    columns=["entity", "id_type", "id_value", "valid_from", "valid_to"]))


# ------------------------------------------------------------------ 09.3 reference data
@pytest.fixture(scope="module")
def syn():
    return generate_panel(SyntheticConfig(n_assets=15, start="2016-01-01", end="2019-12-31"))


def test_ac_09_3_1_reference_as_of_and_reclassification(syn):
    ref = syn.reference
    t = et("2017-06-01 12:00")
    assert (ref.as_of(t).df["available_at"] <= t).all()
    sec = ref.value_on("sector", syn.dates)
    truth = syn.truth["sector"]
    for sym, when in syn.truth["reclassified_at"].items():
        ent = syn.secmaster.resolve("ticker", sym, when)
        before = syn.dates[syn.dates < when][-1]
        assert sec.loc[before, ent] == f"SEC{truth.loc[before, sym]}"
        assert sec.loc[when, ent] == f"SEC{truth.loc[when, sym]}" != sec.loc[before, ent]
    # a reclassification known only later is invisible before its knowledge time
    late = ReferenceData(pd.DataFrame([("E1", "sector", "A", "2020-01-01", None, et("2020-01-01 16:15")),
                                       ("E1", "sector", "B", "2020-03-02", None, et("2020-06-01 16:15"))],
                                      columns=["entity", "field", "value", "valid_from", "valid_to", "available_at"]))
    v = late.value_on("sector", pd.bdate_range("2020-03-02", "2020-06-03"))
    assert v.loc["2020-05-29", "E1"] == "A" and v.loc["2020-06-01", "E1"] == "B"


def test_market_cap_uses_pit_shares(syn):
    mc = market_cap(syn, syn.reference, syn.secmaster)
    c = syn.field("close")
    ok = mc.notna() & c.notna()
    assert ok.values.mean() > 0.8
    # a split multiplies shares and divides the raw price: market cap is continuous through it
    adj = syn.field("adj_factor")
    jumps = (adj / adj.shift(1)).stack()
    jumps = jumps[jumps > 1.5]
    for (d, s) in jumps.index[:3]:
        prev = syn.dates[syn.dates < d][-1]
        assert abs(mc.loc[d, s] / mc.loc[prev, s] - 1) < 0.3


def test_ac_09_3_2_snapshot_reference_warns_and_gates():
    ref = ReferenceData(pd.DataFrame([("E1", "sector", "Tech", "2000-01-01", None, et("2024-01-01"), "vendor",
                                       "snapshot")], columns=["entity", "field", "value", "valid_from", "valid_to",
                                                              "available_at", "source", "pit_quality"]))
    assert ref.quality_issues() == [("WARN", "snapshot_reference",
                                     "sector: snapshot-quality classification applied to history")]
    assert not reference_gate(ref, ["sector"])[0]
    assert reference_gate(ref, ["sector"], waived=True)[0]


# ------------------------------------------------------------------ 09.4 fetchers
def _write_csvs(d, syms=("AAA", "BBB"), start="2024-01-02", end="2024-03-28"):
    d.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(1)
    for s in syms:
        c = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                      "adj_close": c, "volume": 1e6}).to_csv(d / f"{s}.csv", index=False)
    return list(syms)


def _csv_payload(tmp_path, params):
    return CSVFetcher(tmp_path / "csv").extract(CSVFetcher().transform_query(params), {})  # recorded payload


def _universe_payload(tmp_path, params):
    """Delisting-aware vendor export (SPEC-17 §17.1): securities.csv + prices/*.csv, one name dead mid-window."""
    d = tmp_path / "universe"
    _write_csvs(d / "prices")
    pd.DataFrame({"symbol": ["AAA", "BBB"], "cik": ["1", "2"], "first_date": ["2024-01-02", "2024-01-02"],
                  "last_date": ["", "2024-02-29"], "delist_return": ["", "-0.3"]}).to_csv(d / "securities.csv",
                                                                                         index=False)
    f = CSVUniverseFetcher(d)
    return f.extract(f.transform_query(params), {})


def _provider_payload(provider):
    """SPEC-18 provider fetchers: documented response shapes from the recorded fixtures in test_spec18."""
    def make(tmp_path, params):
        import json

        from test_spec18_providers import EQ_PRICES, EQ_SPLITS, FMP_DIVADJ, FMP_FULL, FMP_SPLITS

        from quantfund.data.adapters.base import RawPayload

        body = ({"AAPL": {"full": FMP_FULL, "divadj": FMP_DIVADJ, "splits": FMP_SPLITS}} if provider == "fmp"
                else {"AAPL": {"prices": [EQ_PRICES], "splits": [EQ_SPLITS]}})
        return RawPayload.make(json.dumps(body).encode(), url="fixture")
    return make


FIXTURES = {"csv": (CSVFetcher, _csv_payload), "yfinance": (YFinanceFetcher, _csv_payload),
            "csv_universe": (CSVUniverseFetcher, _universe_payload)}
PROVIDER_PARAMS = {"symbols": ["AAPL"], "start": "2020-08-28", "end": "2020-08-31"}


def test_ac_09_4_3_every_registered_fetcher_passes_conformance(tmp_path):
    syms = _write_csvs(tmp_path / "csv")
    params = {"symbols": syms, "start": "2024-01-02", "end": "2024-03-28"}
    from quantfund.data.providers.equibles import EquiblesPriceFetcher
    from quantfund.data.providers.fmp import FMPPriceFetcher

    FIXTURES["fmp"] = (FMPPriceFetcher, _provider_payload("fmp"))
    FIXTURES["equibles"] = (EquiblesPriceFetcher, _provider_payload("equibles"))
    assert set(REGISTRY) <= set(FIXTURES), f"fetchers without a fixture: {set(REGISTRY) - set(FIXTURES)}"
    for name in REGISTRY:
        factory, payload = FIXTURES[name]
        p = PROVIDER_PARAMS if name in ("fmp", "equibles") else params
        conformance(factory(), payload(tmp_path, p), p)  # AC-09.4.1 runs inside, with sockets blocked


def test_ac_09_4_1_transform_does_no_io(tmp_path):
    syms = _write_csvs(tmp_path / "csv")
    f = CSVFetcher(tmp_path / "csv")
    q = f.transform_query({"symbols": syms, "start": "2024-01-02", "end": "2024-03-28"})
    raw = f.extract(q, {})
    (tmp_path / "csv" / "AAA.csv").unlink()  # the files are gone; transform must not need them
    assert len(f.transform(q, raw).frame) == 2 * 63


def test_ac_09_4_2_raw_archive_reproduces_dataset(tmp_path):
    syms = _write_csvs(tmp_path / "csv")
    store = ParquetStore(tmp_path / "store")
    f = CSVFetcher(tmp_path / "csv")
    run(f, {"symbols": syms, "start": "2024-01-02", "end": "2024-03-28"}, store=store, name="prices",
        now=datetime(2024, 6, 1, tzinfo=UTC))
    meta = store.meta("prices")
    assert len(meta["raw_sha256"]) == 64 and meta["fetcher"] == "csv"
    for s in syms:
        (tmp_path / "csv" / f"{s}.csv").unlink()  # vendor history gone or revised: the archive still re-derives
    assert reproduce(store, "prices", CSVFetcher())[0]
    raw = tmp_path / "store" / "prices" / "v=1" / "raw.bin"
    raw.write_bytes(raw.read_bytes().replace(b"1000000", b"1000001", 1))
    ok, detail = reproduce(store, "prices", CSVFetcher())
    assert not ok and "sha256" in detail


def test_ac_09_4_4_partial_bar_never_present(tmp_path):
    syms = _write_csvs(tmp_path / "csv", end="2024-03-28")
    params = {"symbols": syms, "start": "2024-01-02", "end": "2024-03-28"}
    intraday = et("2024-03-28 13:00").to_pydatetime()
    p = run(CSVFetcher(tmp_path / "csv"), params, now=intraday)
    assert p.dates[-1] == pd.Timestamp("2024-03-27")
    after = et("2024-03-28 16:01").to_pydatetime()
    assert run(CSVFetcher(tmp_path / "csv"), params, now=after).dates[-1] == pd.Timestamp("2024-03-28")


# ------------------------------------------------------------------ 09.5 EDGAR
@pytest.mark.parametrize("acceptance,filing_date,expected", [
    ("2024-03-06 08:00", None, "2024-03-06"),
    ("2024-03-06 16:05", None, "2024-03-07"),
    ("2024-03-08 17:45", None, "2024-03-11"),  # Friday evening -> Monday
    (None, "2024-03-06", "2024-03-07"),  # acceptance missing -> filing date + 1 business day
    ("2024-07-03 17:00", None, "2024-07-05"),  # across the Independence Day holiday
    ("2024-03-06 16:00", None, "2024-03-06"),  # exactly at the close
])
def test_ac_09_5_1_timing_table(acceptance, filing_date, expected):
    acc = parse_acceptance(acceptance.replace(" ", "T") + ".000Z") if acceptance else None
    assert first_decision_close(filing_available_at(acc, filing_date)) == pd.Timestamp(expected)


def test_acceptance_is_read_as_eastern():
    assert parse_acceptance("2023-11-02T18:08:27.000Z") == pd.Timestamp("2023-11-02 22:08:27", tz="UTC")


def test_ac_09_5_2_rate_limiter_never_exceeds_max_rps():
    clock = [0.0]
    stamps = []
    lim = RateLimiter(8.0, clock=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    for k in range(100):
        clock[0] += 0.01 if k % 3 else 0.0  # bursty caller
        lim.wait()
        stamps.append(clock[0])
    s = np.array(stamps)
    worst = max(int(((s >= t) & (s < t + 1.0)).sum()) for t in s)
    assert worst <= 8


class FakeSEC:
    """Replays recorded responses (AC-09.5.3): no test touches the network."""

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, url, headers):
        self.calls.append((url, headers))
        return self.responses.pop(0)


SUBMISSIONS = {"cik": "320193", "filings": {"recent": {
    "accessionNumber": ["0000320193-24-000006", "0000320193-24-000010"], "form": ["10-Q", "8-K"],
    "filingDate": ["2024-02-02", "2024-03-06"], "reportDate": ["2023-12-30", "2024-03-06"],
    "acceptanceDateTime": ["2024-02-01T18:03:41.000Z", ""]}}}


def test_ac_09_5_3_client_backoff_user_agent_and_fixture_replay(tmp_path, monkeypatch):
    monkeypatch.delenv("QF_SEC_USER_AGENT", raising=False)
    with pytest.raises(EdgarError, match="User-Agent"):
        EdgarClient()
    with pytest.raises(EdgarError, match="max_rps"):
        EdgarClient("Test Org ops@example.org", max_rps=20)
    body = json.dumps(SUBMISSIONS).encode()
    fake = FakeSEC([(429, {"Retry-After": "3"}, b""), (200, {}, body)])
    slept = []
    c = EdgarClient("Test Org ops@example.org", transport=fake, sleep=slept.append, cache_dir=tmp_path / "raw",
                    limiter=RateLimiter(8, clock=lambda: 0.0, sleep=lambda s: None))
    sub = c.submissions(320193)
    assert slept == [3.0] and fake.calls[0][0].endswith("CIK0000320193.json")
    assert fake.calls[0][1]["User-Agent"] == "Test Org ops@example.org"
    assert len(list((tmp_path / "raw").glob("*.bin"))) == 1
    f = filings_frame(sub)
    assert f["decision_date"].tolist() == [pd.Timestamp("2024-02-02"), pd.Timestamp("2024-03-07")]
    assert (f["available_at"] >= f["acceptance"].fillna(pd.Timestamp.min.tz_localize("UTC"))).all()
    with pytest.raises(EdgarError, match="404"):
        EdgarClient("Test Org ops@example.org", transport=FakeSEC([(404, {}, b"")]), sleep=lambda s: None).submissions(1)


# ------------------------------------------------------------------ 09.9 redundancy
def test_ac_09_9_1_unit_scale(syn):
    df = syn.frame.copy()
    m = (df["symbol"] == "S000") & (df["date"] == syn.dates[300])
    assert m.sum() == 1
    df.loc[m, ["open", "high", "low", "close"]] *= 100
    rep = validate_panel(Panel(df))
    assert not rep.ok and rep.by_check().get("unit_scale") == 1


def test_ac_09_9_2_cross_source(syn):
    df = syn.frame.copy()
    for sym, f in (("S002", 1.02), ("S004", 1.006)):
        m = (df["symbol"] == sym) & (df["date"] == syn.dates[600])
        assert m.sum() == 1
        df.loc[m, ["close", "high"]] *= f
    issues = cross_source_check(syn, Panel(df))
    got = {(i.symbol, i.severity) for i in issues}
    assert got == {("S002", Severity.ERROR), ("S004", Severity.WARN)}
    assert not cross_source_check(syn, syn)


def test_ac_09_9_3_live_preflight_aborts_on_canary(tmp_path):
    data = DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15)
    from quantfund.pipeline import load_panel

    panel = load_panel(FundConfig(data=data))
    close = float(panel.field("close")["S000"].dropna().iloc[-1])
    limits = RiskLimits(max_weight=0.25, max_order_notional_pct=0.3, net_min=-0.2, net_max=0.2)
    base = dict(construction={"rebalance": "daily", "max_weight": 0.2}, limits=limits)
    good = FundConfig(state_dir=str(tmp_path / "a"), data=data.model_copy(update={
        "canaries": {"S000": {"close": (close * 0.5, close * 2)}}}), **base)
    bad = FundConfig(state_dir=str(tmp_path / "b"), data=data.model_copy(update={
        "canaries": {"S000": {"close": (close * 3, close * 4)}}}), **base)
    assert run_daily(good, panel, PaperBroker(fill_mode="immediate"), panel.dates[-1],
                     printer=lambda *_: None).status in ("trade", "traded", "hold")
    out = run_daily(bad, panel, PaperBroker(fill_mode="immediate"), panel.dates[-1], printer=lambda *_: None)
    assert out.status == "halted_preflight" and "[FAIL] canaries" in out.detail["preflight"]
    assert canary_check(panel, {"NOPE": {"close": (1, 2)}})[0].check == "canary"
