"""SPEC-08 Phase-0 exit tests: journal-first runner, crash recovery, fill-aware reconciliation,
working-order reservations and the backtest participation cap (defects D2-D5)."""

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from quantfund.backtest import BacktestConfig, run_backtest
from quantfund.core.config import DataConfig, FundConfig
from quantfund.core.persist import ConcurrentWriter, Journal, WriterLock
from quantfund.costs import ZERO_COST
from quantfund.data import Panel
from quantfund.execution import PaperBroker, Side, check_orders, client_order_id
from quantfund.execution.journal import reconcile as naive_reconcile
from quantfund.execution.orders import Fill, Order
from quantfund.live import run_daily
from quantfund.live.runner import StateStore, recover
from quantfund.pipeline import load_panel
from quantfund.risk.limits import RiskLimits

QUIET = {"printer": lambda *_: None}


@pytest.fixture(scope="module")
def panel():
    return load_panel(FundConfig(data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15)))


def _cfg(tmp_path, name="state"):
    return FundConfig(state_dir=str(tmp_path / name), ledger_path=str(tmp_path / "ledger.jsonl"),
                      data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15),
                      construction={"rebalance": "daily", "max_weight": 0.2},
                      limits=RiskLimits(max_weight=0.25, max_order_notional_pct=0.3, net_min=-0.2, net_max=0.2))


def _open_prices(panel, day):
    return panel.field("open").loc[day].dropna().to_dict()


# ------------------------------------------------------------------ AC-08.3: overnight fills
def test_ac_08_3_1_overnight_fill_is_clean_and_naive_check_would_halt(panel, tmp_path):
    cfg = _cfg(tmp_path)
    broker = PaperBroker(cfg.initial_capital, state_path=tmp_path / "paper.json", fill_mode="next_open")
    d1, d2 = panel.dates[-2], panel.dates[-1]
    out1 = run_daily(cfg, panel, broker, d1, **QUIET)
    assert out1.status == "traded" and broker.open_orders() and not broker.positions()
    broker.settle(_open_prices(panel, d2))  # orders fill at the next session open
    st = StateStore(cfg.state_dir)
    assert naive_reconcile(st.snapshot(), broker.positions()), "regression: the old check would have halted"
    out2 = run_daily(cfg, panel, broker, d2, **QUIET)
    assert out2.status in ("traded", "hold"), out2.detail
    fills = st.journal.events("fill")
    assert {f["payload"]["coid"] for f in fills} >= {o["id"] for o in out1.detail["orders"]}


def test_ac_08_3_2_manual_trade_at_broker_halts(panel, tmp_path):
    cfg = _cfg(tmp_path)
    broker = PaperBroker(cfg.initial_capital, state_path=tmp_path / "paper.json", fill_mode="immediate")
    run_daily(cfg, panel, broker, panel.dates[-2], **QUIET)
    broker._pos["S001"] = broker._pos.get("S001", 0) + 50  # someone trades by hand at the broker
    broker._fills.append(Fill("manual-1", "S001", 50, 10.0, 0.0, "2099-01-01T00:00:00+00:00"))
    out = run_daily(cfg, panel, broker, panel.dates[-1], **QUIET)
    assert out.status == "halted_preflight" and "unexplained_fills=1" in out.detail["recon"]
    assert StateStore(cfg.state_dir).journal.events("recon_break")


# ------------------------------------------------------------------ AC-08.1.1: every crash point
class Crash(BaseException):
    """Simulated process death (BaseException so nothing in the runner can swallow it)."""


class CountingBroker(PaperBroker):
    """Counts how many times each client_order_id reaches the venue."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls: Counter = Counter()

    def submit(self, order):
        self.calls[order.client_order_id] += 1
        return super().submit(order)


def _crash_at(monkeypatch, n):
    real = Journal.append
    count = {"i": 0}

    def flaky(self, event, **payload):
        count["i"] += 1
        if count["i"] == n:
            raise Crash(f"crash before journal write #{n} ({event})")
        return real(self, event, **payload)

    monkeypatch.setattr(Journal, "append", flaky)
    return lambda: monkeypatch.setattr(Journal, "append", real)


@pytest.mark.parametrize("fill_mode", ["immediate", "next_open"])
def test_ac_08_1_1_crash_at_every_write_point_never_duplicates(panel, tmp_path, monkeypatch, fill_mode):
    day = panel.dates[-1]
    clean_cfg = _cfg(tmp_path, "clean")
    clean = CountingBroker(clean_cfg.initial_capital, fill_mode=fill_mode)
    n0 = len(Journal(tmp_path / "probe.jsonl")._lines())
    assert run_daily(clean_cfg, panel, clean, day, **QUIET).status == "traded"
    n_writes = len(StateStore(clean_cfg.state_dir).journal._lines()) - n0
    assert n_writes > 5
    for n in range(1, n_writes + 1):
        cfg = _cfg(tmp_path, f"crash{n}")
        broker = CountingBroker(cfg.initial_capital, fill_mode=fill_mode)
        restore = _crash_at(monkeypatch, n)
        with pytest.raises(Crash):
            run_daily(cfg, panel, broker, day, **QUIET)
        restore()
        out = run_daily(cfg, panel, broker, day, **QUIET)  # restart: same date, not yet completed
        assert out.status in ("traded", "trade", "hold"), (n, out.status, out.detail)
        assert max(broker.calls.values(), default=0) <= 1, f"crash point {n}: duplicate submission"
        # immediate fills: the restart sizes from a NAV already net of pre-crash commissions -> <= 1 share
        tol = 1 if fill_mode == "immediate" else 0
        pos, ref = broker.positions(), clean.positions()
        assert set(pos) == set(ref) and all(abs(pos[s] - ref[s]) <= tol for s in ref), f"crash point {n}: book differs"
        assert {o.client_order_id for o in broker.open_orders()} == {o.client_order_id for o in clean.open_orders()}
        StateStore(cfg.state_dir).journal.validate()
        assert run_daily(cfg, panel, broker, day, **QUIET).status == "skipped_already_logged"


def test_recovery_resolves_intents(tmp_path):
    st = StateStore(tmp_path)
    broker = PaperBroker(fill_mode="next_open")
    o = Order("coid-at-broker", "S001", Side.BUY, 10, ref_price=10.0)
    broker.submit(o)
    st.journal.append("order_intent", coid="coid-at-broker", symbol="S001", qty=10, ref_price=10.0, as_of="x")
    st.journal.append("order_intent", coid="coid-never-sent", symbol="S002", qty=5, ref_price=10.0, as_of="x")
    ok, _ = recover(st, broker)
    assert ok and not st.pending_intents()
    assert [e["payload"]["coid"] for e in st.journal.events("order_submitted")] == ["coid-at-broker"]
    assert [e["payload"]["coid"] for e in st.journal.events("order_abandoned")] == ["coid-never-sent"]
    st.journal.append("order_intent", coid="c3", symbol="S003", qty=1, ref_price=1.0, as_of="x")
    broker.connected = False
    assert recover(st, broker)[0] is False  # never guess while the broker is unreachable


# ------------------------------------------------------------------ AC-08.1.2/3/4 at runner level, HALT
def test_runner_refuses_concurrent_writer(panel, tmp_path):
    cfg = _cfg(tmp_path)
    with WriterLock(cfg.state_dir), pytest.raises(ConcurrentWriter):
        run_daily(cfg, panel, PaperBroker(), panel.dates[-1], **QUIET)


def test_runner_halts_on_tampered_journal(panel, tmp_path):
    cfg = _cfg(tmp_path)
    broker = PaperBroker(fill_mode="immediate")
    run_daily(cfg, panel, broker, panel.dates[-2], **QUIET)
    p = StateStore(cfg.state_dir).journal.path
    lines = p.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["payload"]["forced"] = True
    lines[0] = json.dumps(rec, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    assert run_daily(cfg, panel, broker, panel.dates[-1], **QUIET).status == "halted_corrupt_state"


def test_halt_sentinel_stops_before_anything(panel, tmp_path):
    cfg = _cfg(tmp_path)
    st = StateStore(cfg.state_dir)
    st.halt_file.write_text("ops")
    broker = CountingBroker(fill_mode="immediate")
    assert run_daily(cfg, panel, broker, panel.dates[-1], **QUIET).status == "halt_sentinel"
    assert not broker.calls and not st.journal.path.exists()


def test_dry_run_writes_no_journal(panel, tmp_path):
    cfg = _cfg(tmp_path)
    out = run_daily(cfg, panel, PaperBroker(), panel.dates[-1], dry_run=True, **QUIET)
    assert out.status == "dry_run" and not StateStore(cfg.state_dir).journal.path.exists()


# ------------------------------------------------------------------ AC-08.5.1: working-order reservation
def test_ac_08_5_1_working_orders_are_reserved():
    broker = PaperBroker(cash=100_000, fill_mode="next_open")
    broker.submit(Order("wo", "A", Side.BUY, 400, ref_price=10.0))  # 4% working, unfilled
    new = Order(client_order_id("s", "A", "d2"), "A", Side.BUY, 200, ref_price=10.0)  # +2%
    lim = RiskLimits(max_weight=0.05, max_order_notional_pct=0.5, net_max=1.0)
    px = pd.Series({"A": 10.0})
    assert check_orders([new], {}, px, 100_000, lim)[0].accepted  # ignoring working orders: passes
    res = check_orders([new], {}, px, 100_000, lim, open_orders=broker.open_orders())
    assert not res[0].accepted and res[0].reason == "max_weight"


# ------------------------------------------------------------------ AC-08.6: participation cap
def _one_asset_panel(n=60, volume=1000.0, spike_day=None):
    idx = pd.bdate_range("2021-01-04", periods=n)
    c = pd.Series(100.0, index=idx)
    vol = pd.Series(volume, index=idx)
    if spike_day is not None:
        vol.iloc[spike_day] = volume * 1000
    df = pd.DataFrame({"date": idx, "symbol": "A", "open": c.values, "high": c.values * 1.01, "low": c.values * 0.99,
                       "close": c.values, "volume": vol.values, "adj_factor": 1.0})
    df["available_at"] = (df["date"] + pd.Timedelta(hours=21, minutes=15)).dt.tz_localize("UTC")
    return Panel(df)


def _target(p, w=1.0):
    t = pd.DataFrame(np.nan, index=p.dates, columns=["A"])
    t.iloc[0] = w
    return t


def test_ac_08_6_1_carry_vs_drop():
    p = _one_asset_panel()  # ADV = 1,000 shares; target = 1e6/100 = 10,000 shares = 10x ADV
    cfg = dict(cost_model=ZERO_COST, initial_capital=1e6, max_participation=0.1, borrow_bps_annual=0.0)
    carry = run_backtest(p, _target(p), BacktestConfig(**cfg, residual_policy="carry"))
    filled = carry.positions["A"]
    assert filled.iloc[1] == 100 and filled.iloc[-1] > filled.iloc[1]
    assert (carry.participation["A"] <= 0.1 + 1e-12).all()
    assert (filled.diff().fillna(0) >= 0).all()
    drop = run_backtest(p, _target(p), BacktestConfig(**cfg, residual_policy="drop"))
    assert drop.positions["A"].iloc[-1] == 100
    assert (drop.missed["reason"] == "participation_cap").sum() == 1
    # 3x ADV with cap 0.1 needs >= 30 sessions under carry
    p3 = _one_asset_panel(n=80, volume=1000.0)
    c3 = run_backtest(p3, _target(p3, 0.3), BacktestConfig(**cfg))  # 3,000 shares = 3x ADV
    reached = c3.positions["A"][c3.positions["A"] >= 3000]
    assert len(reached) and p3.dates.get_loc(reached.index[0]) >= 30


def test_ac_08_6_2_none_equals_unbinding_cap(panel=None):
    from quantfund.data import SyntheticConfig, generate_panel
    from quantfund.portfolio import ConstructionConfig, scores_to_weights
    from quantfund.signals import get_strategy

    p = generate_panel(SyntheticConfig(n_assets=12, start="2016-01-01", end="2018-12-31", seed=4))
    w = scores_to_weights(get_strategy("momentum_12_1")(p, {}), p.field("close", adjusted=True).pct_change(),
                          ConstructionConfig(max_weight=0.3))
    a = run_backtest(p, w, BacktestConfig(max_participation=None))
    b = run_backtest(p, w, BacktestConfig(max_participation=1e9))
    pd.testing.assert_series_equal(a.equity, b.equity)


def test_ac_08_6_3_capacity_sweep():
    """Revised AC-08.6.3. Without a cap, Sharpe is non-increasing in AUM (impact grows). With a cap,
    realised Sharpe is NOT a capacity measure (forced slow trading can even help a persistent signal);
    the implementation gap and the unfilled share rise with AUM instead."""
    from quantfund.data import SyntheticConfig, generate_panel
    from quantfund.portfolio import ConstructionConfig, scores_to_weights
    from quantfund.research.stats import sharpe
    from quantfund.signals import get_strategy

    p = generate_panel(SyntheticConfig(n_assets=20, start="2014-01-01", end="2019-12-31", seed=9, alpha_kappa=0.0008))
    w = scores_to_weights(get_strategy("momentum_12_1")(p, {}), p.field("close", adjusted=True).pct_change(),
                          ConstructionConfig(max_weight=0.2))
    aums = (1e6, 1e8, 1e10)
    uncapped = [sharpe(run_backtest(p, w, BacktestConfig(initial_capital=a, fractional=True,
                                                         max_participation=None)).returns) for a in aums]
    assert uncapped[0] >= uncapped[1] >= uncapped[2]
    close = p.field("close").reindex(columns=w.columns)
    gaps = []
    for a in aums:
        r = run_backtest(p, w, BacktestConfig(initial_capital=a, fractional=True))
        gaps.append(float((r.unfilled.abs() * close).sum(axis=1).div(r.equity).mean()))
    assert gaps[0] <= gaps[1] <= gaps[2] and gaps[2] > gaps[0]


def test_ac_08_6_4_cap_uses_only_past_volume():
    """A volume spike ON the fill day must not raise that day's allowed fill."""
    cfg = BacktestConfig(cost_model=ZERO_COST, max_participation=0.1, borrow_bps_annual=0.0)
    base = run_backtest(_one_asset_panel(), _target(_one_asset_panel()), cfg)
    spiked_p = _one_asset_panel(spike_day=1)
    spiked = run_backtest(spiked_p, _target(spiked_p), cfg)
    assert spiked.positions["A"].iloc[1] == base.positions["A"].iloc[1] == 100


def test_d6_rebalance_dates_use_calendar_not_data_end(panel):
    """Regression for D6: a monthly strategy must not treat the last day of a truncated panel as month-end."""
    from quantfund.portfolio.construction import rebalance_dates

    full = rebalance_dates(panel.dates, "monthly")
    mid_month = pd.Timestamp("2019-12-27")
    truncated = rebalance_dates(panel.dates[panel.dates <= mid_month], "monthly")
    assert mid_month not in truncated
    assert set(truncated) == {d for d in full if d <= mid_month}
    assert pd.Timestamp("2019-12-31") in full


def test_d6_live_monthly_strategy_holds_mid_month(panel, tmp_path):
    cfg = _cfg(tmp_path).model_copy(update={"construction": _cfg(tmp_path).construction.model_copy(update={"rebalance": "monthly"})})
    broker = PaperBroker(fill_mode="immediate")
    assert run_daily(cfg, panel, broker, "2019-12-27", **QUIET).status == "hold"
    assert run_daily(cfg, panel, broker, "2019-12-31", **QUIET).status == "traded"
