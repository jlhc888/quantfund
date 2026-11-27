"""SPEC-17 §17.5 Congressional trades: real PTR parsing, paper exclusion, conservative timing, point-in-time
ticker resolution, raw-archive reproducibility, planted signal and the trade-date look-ahead."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from quantfund.core.calendar import close_time_utc
from quantfund.core.config import DataConfig, FundConfig
from quantfund.data.congress import (
    HouseClient,
    available_at,
    ingest,
    is_paper,
    parse_bundle,
    parse_index,
    parse_ptr_text,
)
from quantfund.data.secmaster_build import assemble, from_vendor
from quantfund.data.store import ParquetStore
from quantfund.data.synthetic_facts import FactBundle
from quantfund.features.congress import congress_activity
from quantfund.labels import forward_open_returns
from quantfund.pipeline import load_panel
from quantfund.research.ic import ic_series, ic_summary
from quantfund.signals.strategies import get_strategy

FX = Path(__file__).parent / "fixtures" / "congress"


def test_real_ptr_rows_parse():
    head, rows = parse_ptr_text((FX / "20033751.txt").read_text())
    assert head["name"] == "Hon. Richard W. Allen" and head["district"] == "GA12"
    assert head["signed"] == pd.Timestamp("2026-01-15")
    r = pd.DataFrame(rows).set_index("exch_ticker")
    assert r.loc["FERG", "type"] == "purchase" and r.loc["FERG", "owner"] == "spouse"
    assert r.loc["FERG", "amount_low"] == 15001 and r.loc["FERG", "amount_high"] == 50000  # amount split over lines
    assert r.loc["NFLX", "type"] == "sale" and r.loc["NFLX", "tx_date"] == pd.Timestamp("2025-12-12")
    assert r.loc["FERG", "asset"] == "Ferguson Enterprises Inc. Common Stock" and r.loc["FERG", "asset_type"] == "ST"


def test_real_ptr_with_page_break_and_funds():
    _, rows = parse_ptr_text((FX / "20034201.txt").read_text())
    df = pd.DataFrame(rows)
    assert len(df) == 9 and (df["type"] == "partial_sale").all() and (df["owner"] == "self").all()
    assert {"AMZN", "AAPL", "T", "BRK.B", "PYPL", "SPYB"} <= set(df["exch_ticker"].dropna())
    assert df.loc[df["asset"].str.contains("Invesco QQQ"), "asset_type"].iloc[0] == "OT"
    assert df["exch_ticker"].isna().sum() == 2  # the two funds listed without a ticker stay unresolved
    assert df.iloc[-1]["description"].startswith("The full transaction")  # row continues after a page header


def test_index_and_paper_detection():
    idx = parse_index((FX / "2026FD-excerpt.xml").read_bytes())
    ptr = idx[idx["filing_type"] == "P"]
    assert set(ptr["doc_id"]) == {"20034201", "20033751", "9116249", "8221321"}
    assert ptr.set_index("doc_id").loc["20033751", "filed_date"] == pd.Timestamp("2026-01-15")
    assert [is_paper(d) for d in ("20034201", "8221321", "9116249")] == [False, True, True]


def _fake_house(pdfs):
    xml = (FX / "2026FD-excerpt.xml").read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("2026FD.xml", xml)
    calls = []

    def transport(url, headers):
        calls.append(url)
        assert headers["User-Agent"] == "quantfund-research/0.1"
        if url.endswith("2026FD.zip"):
            return 200, buf.getvalue()
        doc = url.rsplit("/", 1)[-1][:-4]
        return (200, pdfs[doc]) if doc in pdfs else (404, b"")
    return transport, calls


def _client(tmp_path):
    texts = {b"pdf-20034201": (FX / "20034201.txt").read_text(), b"pdf-20033751": (FX / "20033751.txt").read_text()}
    transport, calls = _fake_house({"20034201": b"pdf-20034201", "20033751": b"pdf-20033751"})
    return HouseClient(transport, min_interval=0, cache_dir=tmp_path / "raw", to_text=texts.get), calls


def test_ac_17_5_2_paper_ptrs_never_fetched_and_counted(tmp_path):
    cl, calls = _client(tmp_path)
    bundle = cl.extract(2026)
    assert not any("8221321" in u or "9116249" in u for u in calls)  # scans are listed, never downloaded
    rows, rep = parse_bundle(bundle)
    assert rep["paper"] == 2 and rep["parsed"] == 2 and rep["rows"] == 11
    assert set(rows["doc_id"]) == {"20034201", "20033751"}


def test_ac_17_5_1_available_the_session_after_filing():
    filed = pd.Timestamp("2026-01-15")  # a Thursday: filed date, no time
    assert available_at(filed) == close_time_utc(pd.Timestamp("2026-01-16"))
    assert available_at(pd.Timestamp("2026-01-16")) == close_time_utc(pd.Timestamp("2026-01-20"))  # Fri -> Tue (MLK)
    p = load_panel(FundConfig(data=DataConfig(start="2025-06-02", end="2026-03-31", synthetic_assets=12)))
    sym = p.symbols[0]
    tx = pd.DataFrame([{"doc_id": "2", "row": 0, "member": "A", "district": "", "owner": "self", "asset": "x",
                        "exch_ticker": sym, "asset_type": "ST", "type": "purchase", "tx_date": pd.Timestamp("2025-12-01"),
                        "notification_date": None, "filed_date": pd.Timestamp("2026-01-14"),
                        "amount_low": 1001.0, "amount_high": 15000.0, "description": None,
                        "available_at": available_at(pd.Timestamp("2026-01-14"))}])
    p.facts = FactBundle(congress=tx)
    net, rep = congress_activity(p, window_days=30)
    assert net.loc[:"2026-01-14", sym].abs().sum() == 0  # 44 days after the trade: still invisible on filing day
    assert net.loc["2026-01-15", sym] == 1 and rep["resolution_rate"] == 1.0


def test_ac_17_5_3_resolution_rate_and_reused_tickers(tmp_path):
    sec = pd.DataFrame([{"symbol": "ABC1", "exch_ticker": "ABC", "cik": "111", "first_date": "2025-06-02",
                         "last_date": "2025-10-31"},
                        {"symbol": "ABC", "exch_ticker": "ABC", "cik": "222", "first_date": "2025-12-01",
                         "last_date": None}])
    p = load_panel(FundConfig(data=DataConfig(start="2025-06-02", end="2026-03-31", synthetic_assets=4)))
    p.secmaster = assemble(from_vendor(sec), today="2026-03-31")[0]
    base = {"doc_id": "2", "member": "A", "district": "", "owner": "self", "asset": "x", "asset_type": "ST",
            "type": "purchase", "notification_date": None, "amount_low": 1.0, "amount_high": 2.0, "description": None}
    rows = [base | {"row": 0, "exch_ticker": "ABC", "tx_date": pd.Timestamp("2025-09-02"),
                    "filed_date": pd.Timestamp("2025-10-01")},          # the dead company A traded
            base | {"row": 1, "exch_ticker": "ABC", "tx_date": pd.Timestamp("2025-11-10"),
                    "filed_date": pd.Timestamp("2025-11-20")},          # nobody held ABC that day
            base | {"row": 2, "exch_ticker": "QQQQ", "tx_date": pd.Timestamp("2026-01-05"),
                    "filed_date": pd.Timestamp("2026-01-20")},
            base | {"row": 3, "exch_ticker": None, "asset_type": "OT", "tx_date": pd.Timestamp("2026-01-05"),
                    "filed_date": pd.Timestamp("2026-01-20")}]
    tx = pd.DataFrame(rows)
    tx["available_at"] = [available_at(f) for f in tx["filed_date"]]
    p.facts = FactBundle(congress=tx)
    _, rep = congress_activity(p)
    assert rep["eligible"] == 3 and rep["resolved"] == 1 and rep["resolution_rate"] == pytest.approx(1 / 3)
    assert rep["other_asset_types"] == 1 and rep["unresolved_tickers"] == {"ABC": 1, "QQQQ": 1}


def test_ingest_appends_archives_and_reproduces(tmp_path):
    st = ParquetStore(tmp_path / "store")
    cl, calls = _client(tmp_path)
    rows, rep = ingest(cl, st, 2026)
    assert len(st.read("congress")) == 11 and rep["paper"] == 2
    raw_name = [n for n in (tmp_path / "store").iterdir() if n.name.startswith("congress_raw_2026")][0].name
    bundle = json.loads(st.attachment(raw_name, "raw.json"))
    again, _ = parse_bundle(bundle)  # offline re-derivation from the archived bytes
    pd.testing.assert_frame_equal(again.reset_index(drop=True), rows.reset_index(drop=True))
    n_calls = len(calls)
    ingest(cl, st, 2026)  # second run: nothing new to fetch beyond the index
    assert len(calls) == n_calls + 1 and len(st.read("congress")) == 11


@pytest.fixture(scope="module")
def syn():
    return load_panel(FundConfig(data=DataConfig(start="2013-01-01", end="2019-12-31", synthetic_assets=30,
                                                 facts="synthetic")))


def test_planted_signal_recovered_and_trade_date_is_lookahead(syn):
    fwd = forward_open_returns(syn.field("open", adjusted=True), 21)
    s = get_strategy("congress_net_buy")(syn, {"benchmark": "BENCH"})
    good = ic_summary(ic_series(s, fwd), 21)
    assert good["mean"] > 0.01 and good["t_hac"] > 1.5, good
    leak = syn.facts["congress"].copy()
    leak["available_at"] = [close_time_utc(d) for d in leak["tx_date"]]  # what a trade-date screener sees
    p = syn.between()
    p.facts = FactBundle(syn.facts, congress=leak)
    bad = ic_summary(ic_series(get_strategy("congress_net_buy")(p, {"benchmark": "BENCH"}), fwd), 21)
    assert bad["mean"] > good["mean"] * 1.2, (good["mean"], bad["mean"])


def test_options_and_exchanges_excluded_by_default(syn):
    tx = syn.facts["congress"]
    opt = tx.iloc[:50].assign(asset_type="OP")
    exch = tx.iloc[50:100].assign(type="exchange")
    p = syn.between()
    p.facts = FactBundle(syn.facts, congress=pd.concat([opt, exch], ignore_index=True))
    net, rep = congress_activity(p)
    assert rep["eligible"] == 0 and rep["not_buy_or_sell"] == 50 and rep["other_asset_types"] == 50
    assert float(net.abs().sum().sum()) == 0.0
