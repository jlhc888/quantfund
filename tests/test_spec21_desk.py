"""SPEC-21: market desk, fear and greed composite, system status, broker accounts, strategy overview, watchlist."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantfund.dashboard import controls as C
from quantfund.dashboard import data as D
from quantfund.data.market import (
    MarketConfig,
    merge_news,
    parse_news,
    snapshot,
    unusual_options,
    unusual_volume,
)
from quantfund.data.store import ParquetStore
from quantfund.features.market_mood import band, fear_greed, rolling_percentile
from quantfund.ops import status as S

REPO = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 11, 27, 22, 0, tzinfo=UTC)


def _tree(root: Path) -> dict:
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(root.rglob("*")) if f.is_file()}


def _series(n=400, drift=0.0005, vol=0.01, seed=0, start=100.0):
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(drift + vol * rng.standard_normal(n)))


class FakeSources:
    def __init__(self, symbols, fail=("BAD",)):
        self.symbols, self.fail = symbols, set(fail)

    def history(self, symbols, period="2y"):
        idx = pd.bdate_range("2025-01-01", periods=300)
        rows = []
        for i, s in enumerate(symbols):
            if s in self.fail:
                continue
            c = _series(300, seed=i)
            v = np.full(300, 1e6)
            if s == "SPIKE":
                v[-1] = 4e6
            rows.append(pd.DataFrame({"date": idx, "symbol": s, "close": c, "volume": v}))
        return pd.concat(rows, ignore_index=True)

    def news(self, symbol):
        if symbol in self.fail:
            raise RuntimeError("no feed")
        return [{"uuid": "n1", "title": "Same story", "publisher": "Wire", "link": "https://x/1",
                 "providerPublishTime": 1764280000, "relatedTickers": [symbol]}]

    def option_chains(self, symbol, n_expiries=2):
        return pd.DataFrame({"contractSymbol": [f"{symbol}C1", f"{symbol}C2"], "type": ["call", "put"],
                             "expiry": ["2026-12-04"] * 2, "strike": [100.0, 95.0], "lastPrice": [2.0, 1.0],
                             "volume": [5000, 600], "openInterest": [100, 400], "impliedVolatility": [0.3, 0.4]})


def _cfg():
    return MarketConfig(indices={"^GSPC": "S&P 500", "^VIX": "VIX"}, sectors={"XLK": "Tech"},
                        international={"^KLSE": "Malaysia"}, macro={"SPY": "SPY", "BAD": "broken"},
                        scan={"SPIKE": "Technology", "CALM": "Energy"}, options=["SPY"], news=["SPY", "BAD"])


# ---------------------------------------------------------------------------------------------------- 21.1
def test_ac_21_1_1_snapshot_writes_every_dataset_and_records_failures(tmp_path):
    store = ParquetStore(tmp_path / "store")
    cfg = _cfg()
    cfg.finviz = {"screens": {"relvol": "sh_relvol_o3"}}
    rep = snapshot(store, cfg, FakeSources([]), watchlist=["nvda"], now=NOW,
                   env={"QF_FINVIZ_TOKEN": "tok123"}, finviz_get=lambda url: b"No.,Ticker\n1,AAA\n")
    assert set(rep["written"]) == {"market_prices", "unusual_volume", "market_news", "unusual_options",
                                   "finviz_screen"}
    px, meta = D.store_latest(tmp_path / "store", "market_prices")
    assert "NVDA" in set(px["symbol"]) and "BAD" not in set(px["symbol"])
    assert any("BAD" in e for e in meta["errors"])
    _, nmeta = D.store_latest(tmp_path / "store", "market_news")
    assert any("BAD" in e for e in nmeta["errors"])
    fz, _ = D.store_latest(tmp_path / "store", "finviz_screen")
    assert list(fz["Ticker"]) == ["AAA"]
    assert not any("tok123" in json.dumps(m) for m in rep["errors"].values())


def test_ac_21_1_2_unusual_volume_exact():
    px = FakeSources([]).history(["SPIKE", "CALM"])
    uv = unusual_volume(px, ["SPIKE", "CALM"], 2.5, sectors={"SPIKE": "Technology"})
    assert list(uv["symbol"]) == ["SPIKE"] and uv.iloc[0]["ratio"] == pytest.approx(4.0)
    assert uv.iloc[0]["sector"] == "Technology"
    assert unusual_volume(px, ["SPIKE"], 4.5).empty


def test_ac_21_1_3_unusual_options_exact():
    ch = FakeSources([]).option_chains("SPY")
    uo = unusual_options(ch, "SPY", "2026-11-27", 500, 2.0)
    assert list(uo["contract"]) == ["SPYC1"]  # the put has volume 600 < 2 × 400 open interest
    assert uo.iloc[0]["notional"] == pytest.approx(5000 * 2.0 * 100)
    assert uo.iloc[0]["vol_oi"] == pytest.approx(50.0)


def test_ac_21_1_4_news_formats_and_dedupe():
    old = [{"uuid": "a", "title": "T1", "publisher": "P", "link": "L1", "providerPublishTime": 1764280000,
            "relatedTickers": ["AAPL"]}]
    new = [{"id": "a", "content": {"title": "T1", "pubDate": "2025-11-27T21:46:40Z", "provider": {"displayName": "P"},
                                   "canonicalUrl": {"url": "L1"}}}]
    a, b = parse_news(old, "AAPL"), parse_news(new, "MSFT")
    assert list(a.columns) == list(b.columns)
    assert a.iloc[0]["title"] == b.iloc[0]["title"] and b.iloc[0]["link"] == "L1"
    m = merge_news([a, b])
    assert len(m) == 1 and set(m.iloc[0]["tickers"].split(",")) == {"AAPL", "MSFT"}


# ---------------------------------------------------------------------------------------------------- 21.2
def _market(trend: float, vix_trend: float, n=400, seed=1):
    idx = pd.bdate_range("2024-06-03", periods=n)
    spy = _series(n, drift=0.0, seed=seed)
    spy[-60:] = spy[-61] * np.exp(np.cumsum(np.full(60, trend)))
    vix = 20 * np.exp(np.r_[np.zeros(n - 60), np.cumsum(np.full(60, vix_trend))]) * (1 + 0.02 * np.sin(np.arange(n)))
    tlt = _series(n, drift=0.0, seed=seed + 1)
    return pd.DataFrame({"^GSPC": spy, "SPY": spy, "^VIX": vix, "TLT": tlt, "IEF": tlt, "HYG": spy * 0.5,
                         "RSP": spy * 0.3}, index=idx)


def test_ac_21_2_1_components_are_percentiles_and_vix_inverted():
    x = pd.Series(np.arange(300, dtype=float))
    p = rolling_percentile(x, 252)
    assert p.iloc[-1] == pytest.approx(100.0)
    assert rolling_percentile(-x, 252).iloc[-1] == pytest.approx(0.0)
    up = fear_greed(_market(0.004, -0.01))
    assert 0 <= up["score"] <= 100
    assert up["components"]["volatility"] > 50  # falling VIX is greedy after inversion
    assert up["score"] == pytest.approx(np.mean(list(up["components"].values())))


def test_ac_21_2_2_direction_and_bands_and_weekend_rows():
    up, down = fear_greed(_market(0.004, -0.01)), fear_greed(_market(-0.004, 0.01))
    assert up["score"] > down["score"]
    assert [band(v) for v in (10, 30, 50, 60, 90)] == ["Extreme fear", "Fear", "Neutral", "Greed", "Extreme greed"]
    m = _market(0.004, -0.01)
    weekend = pd.DataFrame({"BTC-USD": [1.0]}, index=[m.index[-1] + pd.Timedelta(days=1)])
    with_weekend = pd.concat([m, weekend]).sort_index()
    assert fear_greed(with_weekend)["score"] == pytest.approx(up["score"])  # a crypto-only row is not a session


# ---------------------------------------------------------------------------------------------------- 21.3
def test_ac_21_3_1_status_never_shows_values(tmp_path):
    store = ParquetStore(tmp_path / "store")
    store.write("market_prices", pd.DataFrame({"a": [1]}), {"source": "market:yahoo", "fetched_at": NOW.isoformat()})
    env = {"QF_FMP_KEY": "SUPERSECRET123", "QF_EQUIBLES_KEY": ""}
    rows = S.provider_rows(tmp_path / "store", tmp_path, env, now=NOW)
    assert "SUPERSECRET123" not in json.dumps(rows, default=str)
    by = {r["provider"]: r for r in rows}
    assert by["Yahoo Finance"]["state"] == "ok"
    assert by["FMP"]["configured"] and by["FMP"]["state"] == "never fetched"
    assert by["Equibles"]["state"] == "not configured"


def test_ac_21_3_2_checks_record_failures_redacted(tmp_path):
    env = {"QF_FMP_KEY": "SUPERSECRET123"}

    def boom():
        raise ConnectionError("GET /quote?apikey=SUPERSECRET123 refused")

    doc = S.run_checks({"bad": boom, "good": lambda: "fine"}, tmp_path / "status.json", env)
    by = {r["name"]: r for r in doc["results"]}
    assert not by["bad"]["ok"] and by["good"]["ok"]
    assert "SUPERSECRET123" not in (tmp_path / "status.json").read_text()
    assert S.read_checks(tmp_path / "status.json")["results"][1]["detail"] == "fine"


# ---------------------------------------------------------------------------------------------------- 21.4/21.5
def test_ac_21_4_1_account_metrics_and_beta():
    idx = pd.bdate_range("2026-01-01", periods=120)
    b = pd.Series(np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, 120))), idx)
    eq = 1e6 * (1 + 0.5 * b.pct_change().fillna(0)).cumprod()
    m = D.equity_metrics(eq)
    r = eq.pct_change().dropna()
    assert m["return"] == pytest.approx(eq.iloc[-1] / eq.iloc[0] - 1)
    assert m["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert m["max_dd"] == pytest.approx((eq / eq.cummax() - 1).min())
    beta = D.rolling_beta(eq.pct_change(), b.pct_change())
    assert beta.dropna().iloc[-1] == pytest.approx(0.5, abs=1e-6)


def _write_config(root: Path, name: str, strategy: str, state: str) -> Path:
    p = root / "configs" / f"{name}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"name: {name}\nstrategy: {strategy}\nstate_dir: {root / state}\n")
    return p


def test_ac_21_5_1_stages(tmp_path):
    from quantfund.core.persist import Journal

    a = _write_config(tmp_path, "papered", "momentum_12_1", "state/a")
    b = _write_config(tmp_path, "bt_only", "composite", "state/b")
    j = Journal(tmp_path / "state" / "a" / "journal.jsonl")
    for d, nav in (("2026-11-24", 1e6), ("2026-11-25", 1.01e6), ("2026-11-26", 1.02e6)):
        j.append("run_completed", as_of=d, nav_after=nav)
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "index.jsonl").write_text(json.dumps({"run_id": "r1", "strategy": "composite", "sharpe": 0.77,
                                                  "cagr": 0.05, "max_drawdown": -0.1}) + "\n")
    (runs / "r1").mkdir()
    ov = D.strategy_overview({"papered": a, "bt_only": b}, runs).set_index("config")
    assert ov.loc["papered", "stage"] == "paper" and ov.loc["papered", "return"] == pytest.approx(0.02)
    assert ov.loc["bt_only", "stage"] == "backtest" and ov.loc["bt_only", "backtest_sharpe"] == pytest.approx(0.77)
    assert np.isnan(ov.loc["bt_only", "sharpe"])


# ---------------------------------------------------------------------------------------------------- 21.6
def test_ac_21_6_1_watchlist_audited(tmp_path):
    wl = C.Watchlist(tmp_path)
    with pytest.raises(C.ControlRefused):
        wl.add("nvda", "")
    with pytest.raises(C.ControlRefused):
        wl.add("not a ticker!", "jon")
    assert wl.add(" nvda ", "jon") == "NVDA"
    wl.add("NVDA", "jon")
    wl.add("^klse", "jon")
    assert wl.symbols() == ["NVDA", "^KLSE"]
    wl.remove("nvda", "jon")
    assert wl.symbols() == ["^KLSE"]
    from quantfund.core.persist import Journal

    Journal(tmp_path / "watchlist.jsonl").validate()
    assert [e["payload"]["by"] for e in Journal(tmp_path / "watchlist.jsonl").events()] == ["jon"] * 3


# ---------------------------------------------------------------------------------------------------- 21.7
def test_ac_21_7_1_views_write_nothing(tmp_path):
    store = ParquetStore(tmp_path / "store")
    snapshot(store, _cfg(), FakeSources([]), now=NOW, env={})
    before = _tree(tmp_path)
    close = D.market_close(tmp_path / "store")
    D.perf_table(close, {"^GSPC": "S&P"}), D.heatmap_frame(close, {"SPIKE": "Technology"})
    D.smart_money(tmp_path / "store"), D.store_latest(tmp_path / "nowhere", "x")
    S.provider_rows(tmp_path / "store", tmp_path, {}), S.read_checks(tmp_path / "none.json")
    D.account_overview(D.discover_configs(REPO / "configs"), close.get("SPY"))
    D.strategy_overview(D.discover_configs(REPO / "configs"), tmp_path / "runs")
    fear_greed(close, ["SPIKE", "CALM"])
    assert _tree(tmp_path) == before
    assert not (tmp_path / "nowhere").exists()


def _render(page, store_dir):
    from pathlib import Path  # AppTest runs this function's source on its own: imports must be inside

    import streamlit as st

    from quantfund.dashboard import app as A

    A.STORE_DIR = Path(store_dir)
    st.markdown(A.CSS, unsafe_allow_html=True)
    A.sidebar()
    getattr(A, page)()


@pytest.mark.parametrize("page", ["page_desk", "page_status", "page_overview", "page_accounts"])
@pytest.mark.parametrize("with_data", [True, False])
def test_ac_21_7_1_pages_render(page, with_data, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    store = tmp_path / "store"
    if with_data:
        snapshot(ParquetStore(store), MarketConfig.load(REPO / "configs" / "market.yaml"),
                 FakeSources([]), now=NOW, env={})
    monkeypatch.chdir(REPO)
    at = AppTest.from_function(_render, args=(page, str(store)), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
