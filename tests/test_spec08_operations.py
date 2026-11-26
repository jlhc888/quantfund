"""SPEC-08 Phase-2 acceptance tests: broker v2 contract, fault drills, unknown outcomes, partial fills/expiry,
approvals, event-driven risk rules, TCA, decision-close sizing (D7), parity replay, qualification gate."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from quantfund.backtest import BacktestConfig, run_backtest
from quantfund.core.config import DataConfig, FundConfig
from quantfund.costs import ZERO_COST, CostModel
from quantfund.data import Panel, SyntheticConfig, generate_panel
from quantfund.execution.broker import FaultyVenue, Mode, PaperBroker, ShadowBroker
from quantfund.execution.contract import broker_contract_checks
from quantfund.execution.orders import Order, Side
from quantfund.execution.reconcile import reconcile_book
from quantfund.execution.tca import estimate_eta, fill_tca, tca_summary
from quantfund.live import run_daily
from quantfund.live.governance import ApprovalStore, check_approval, new_approval, promotion_report
from quantfund.live.qualify import FAULT_KINDS, _fault_drill, run_qualification
from quantfund.live.replay import backtest_for_replay, parity_report, replay_live
from quantfund.live.runner import StateStore
from quantfund.pipeline import load_panel
from quantfund.risk.killswitch import KillLevel
from quantfund.risk.limits import RiskLimits
from quantfund.risk.rules import DailyLossRule, RiskContext, SlippageRule

QUIET = {"printer": lambda *_: None}


class LiveStub(PaperBroker):
    """A venue that reports itself as a LIVE account (no real connectivity)."""

    mode = Mode.LIVE


def _cfg(tmp_path, name="state", **kw):
    base = dict(state_dir=str(tmp_path / name), ledger_path=str(tmp_path / "ledger.jsonl"),
                data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15),
                construction={"rebalance": "daily", "max_weight": 0.2},
                limits=RiskLimits(max_weight=0.25, max_order_notional_pct=0.3, net_min=-0.2, net_max=0.2))
    return FundConfig(**(base | kw))


@pytest.fixture(scope="module")
def panel():
    return load_panel(FundConfig(data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15)))


# ------------------------------------------------------------------ AC-08.2.1 contract suite
@pytest.mark.parametrize("factory", [PaperBroker, lambda: PaperBroker(fill_mode="immediate"), ShadowBroker,
                                     lambda: FaultyVenue(PaperBroker()), LiveStub],
                         ids=["paper_next_open", "paper_immediate", "shadow", "faulty_passthrough", "live_stub"])
def test_ac_08_2_1_contract_suite(factory):
    failed = [(n, d) for n, ok, d in broker_contract_checks(factory) if not ok]
    assert failed == []


# ------------------------------------------------------------------ AC-08.2.2 / AC-08.9.1 fault drills
@pytest.mark.parametrize("kind", FAULT_KINDS)
@pytest.mark.parametrize("n", [1, 3])
def test_ac_08_2_2_fault_scenarios_end_consistent(panel, tmp_path, kind, n):
    ok, detail = _fault_drill(_cfg(tmp_path), panel, lambda: PaperBroker(fill_mode="immediate"), kind, n)
    assert ok, detail


def test_ac_08_9_1_unknown_outcome_resolved_via_get_order(panel, tmp_path):
    cfg = _cfg(tmp_path)
    inner = PaperBroker(fill_mode="next_open")
    out = run_daily(cfg, panel, FaultyVenue(inner, {2: "timeout_after_accept"}), panel.dates[-1], **QUIET)
    assert out.status == "submit_error" and len(inner._orders) == 2  # second order reached the venue
    st = StateStore(cfg.state_dir)
    assert [e["payload"]["coid"] for e in st.journal.events("order_unknown")] == list(inner._orders)[1:2]
    again = run_daily(cfg, panel, inner, panel.dates[-1], **QUIET)
    recovered = [e for e in st.journal.events("order_submitted") if e["payload"].get("recovered")]
    assert again.status in ("traded", "trade") and len(recovered) == 1
    assert len({o for o in inner._orders}) == len(inner._orders)  # no duplicate coids ever reached the venue


# ------------------------------------------------------------------ AC-08.3.3 / 08.3.4 partial fills, expiry, splits
def test_ac_08_3_3_partial_fill_then_opg_expiry_reconciles(panel, tmp_path):
    cfg = _cfg(tmp_path)
    broker = PaperBroker(fill_mode="next_open")
    d1, d2 = panel.dates[-2], panel.dates[-1]
    run_daily(cfg, panel, broker, d1, **QUIET)
    tiny_adv = {o.symbol: 10.0 for o in broker.open_orders()}  # cap = 10% of 10 shares = 1 share per name
    broker.settle(panel.field("open").loc[d2].dropna().to_dict(), adv_shares=tiny_adv, max_participation=0.1)
    states = {o.state for o in broker._orders.values()}
    assert states == {"EXPIRED"} and all(o.filled_qty in (1, -1) for o in broker._orders.values())
    day1 = set(broker._orders)
    out = run_daily(cfg, panel, broker, d2, **QUIET)
    assert out.status in ("traded", "trade"), out.detail  # reconciliation was clean despite partial fills
    closed = StateStore(cfg.state_dir).journal.events("order_closed")
    assert {e["payload"]["coid"] for e in closed} == day1
    assert all(e["payload"]["state"] == "EXPIRED" for e in closed)


def test_ac_08_3_4_split_without_fills_is_ca_suspected():
    rep = reconcile_book({"A": 100}, [], {"A": 200}, set(), set(), set(), ca_symbols={"A"})
    assert rep.clean and rep.ca_suspected == ["A"]
    rep2 = reconcile_book({"A": 100}, [], {"A": 200}, set(), set(), set())
    assert not rep2.clean and rep2.position_breaks == [("A", 100, 200)]


def test_paper_settle_caps_participation_per_symbol_across_orders():
    b = PaperBroker(fill_mode="next_open")
    b.submit(Order("o1", "A", Side.BUY, 50, ref_price=10.0))
    b.submit(Order("o2", "A", Side.BUY, 50, ref_price=10.0))
    b.settle({"A": 10.0}, adv_shares={"A": 600.0}, max_participation=0.1)  # 60 shares in total
    assert b.positions() == {"A": 60} and b.get_order("o1").filled_qty == 50 and b.get_order("o2").filled_qty == 10


# ------------------------------------------------------------------ AC-08.4 approvals
def test_ac_08_4_approvals(panel, tmp_path):
    cfg = _cfg(tmp_path, governance={"require_approval": True})
    broker = PaperBroker(fill_mode="immediate")
    out = run_daily(cfg, panel, broker, panel.dates[-1], **QUIET)
    assert out.status == "halted_preflight" and "approval_valid" in out.detail["preflight"]
    store = ApprovalStore(cfg.state_dir)
    store.grant(new_approval(cfg, Mode.PAPER, "jon", days=30))
    assert check_approval(store, cfg, broker)[0]
    # AC-08.4.2 a config change invalidates it
    changed = cfg.model_copy(update={"initial_capital": 2e6})
    assert not check_approval(store, changed, broker)[0]
    # AC-08.4.3 a PAPER approval against a LIVE account fails; LIVE always needs an approval
    assert "identity" in check_approval(store, cfg, LiveStub())[1]
    live_cfg = _cfg(tmp_path, "live_state")
    assert run_daily(live_cfg, panel, LiveStub(fill_mode="immediate"), panel.dates[-1], **QUIET).status == "halted_preflight"
    # AC-08.4.1 expiry
    assert not check_approval(store, cfg, broker, now=datetime.now(UTC) + timedelta(days=31))[0]
    # research lock requirement
    lock_cfg = cfg.model_copy(update={"governance": cfg.governance.model_copy(update={"require_research_lock": True})})
    store2 = ApprovalStore(tmp_path / "s2")
    store2.grant(new_approval(lock_cfg, Mode.PAPER, "jon"))
    assert not check_approval(store2, lock_cfg, broker, lifecycle_state=lambda: "LOCKED")[0]
    assert check_approval(store2, lock_cfg, broker, lifecycle_state=lambda: "HOLDOUT_PASSED")[0]
    # with a valid approval the run trades, and approval caps override config limits
    store.grant(new_approval(cfg, Mode.PAPER, "jon", caps=RiskLimits(max_weight=0.01, max_order_notional_pct=0.5)))
    out2 = run_daily(cfg, panel, broker, panel.dates[-1], **QUIET)
    assert out2.status in ("trade", "traded") and {r["reason"] for r in out2.detail["rejected"]} == {"max_weight"}


# ------------------------------------------------------------------ AC-08.5 rules
def test_ac_08_5_2_reject_streak_trips_cancel_orders(panel, tmp_path):
    cfg = _cfg(tmp_path)
    inner = PaperBroker(fill_mode="immediate")
    venue = FaultyVenue(inner, dict.fromkeys(range(1, 200), "reject"))  # the venue refuses everything
    out = run_daily(cfg, panel, venue, panel.dates[-2], **QUIET)
    st = StateStore(cfg.state_dir)
    assert out.status in ("traded", "trade") and len(st.journal.events("order_rejected")) >= 3
    assert not inner._orders  # rejects have no side effect
    nxt = run_daily(cfg, panel, inner, panel.dates[-1], **QUIET)
    assert nxt.status == "halted_risk_rule" and st.killswitch.level == KillLevel.CANCEL_ORDERS
    assert not inner._orders  # nothing was sent once the rule latched


def test_reject_streak_rule_unit():
    from quantfund.risk.rules import RejectStreakRule

    ev = [{"event": "order_submitted"}] + [{"event": "order_rejected"}] * 3
    assert RejectStreakRule(3).evaluate(RiskContext(pd.Series(dtype=float), ev)).action == KillLevel.CANCEL_ORDERS
    assert RejectStreakRule(3).evaluate(RiskContext(pd.Series(dtype=float), ev[:3] + [{"event": "order_submitted"}])) is None


def test_ac_08_5_3_slippage_rule():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"excess_bps": 8 + rng.standard_normal(10)})
    assert SlippageRule(3.0, 10).evaluate(RiskContext(pd.Series(dtype=float), tca=df)).action == KillLevel.PAUSE_SIGNALS
    assert SlippageRule(3.0, 10).evaluate(RiskContext(pd.Series(dtype=float), tca=df - 8)) is None


def test_daily_loss_rule_halts_runner(panel, tmp_path):
    assert DailyLossRule(-0.03).evaluate(RiskContext(pd.Series([100.0, 96.0]))) is not None
    cfg = _cfg(tmp_path, rules={"daily_loss": 0.5})  # any non-gain day breaches: forces the path
    broker = PaperBroker(fill_mode="immediate")
    run_daily(cfg, panel, broker, panel.dates[-2], **QUIET)
    out = run_daily(cfg, panel, broker, panel.dates[-1], **QUIET)
    assert out.status == "halted_risk_rule" and StateStore(cfg.state_dir).killswitch.level == KillLevel.PAUSE_SIGNALS
    dry = _cfg(tmp_path, "dry", rules={"daily_loss": 0.5, "dry_run": True})
    b2 = PaperBroker(fill_mode="immediate")
    run_daily(dry, panel, b2, panel.dates[-2], **QUIET)
    assert run_daily(dry, panel, b2, panel.dates[-1], **QUIET).status != "halted_risk_rule"
    assert StateStore(dry.state_dir).journal.events("rule_breach")


# ------------------------------------------------------------------ AC-08.8 TCA
def test_ac_08_8_2_shortfall_decomposes_exactly():
    idx = pd.bdate_range("2021-01-04", periods=3)
    opens = pd.DataFrame({"A": [100.0, 101.0, 102.0]}, idx)
    fills = [{"coid": "c", "symbol": "A", "qty": 100, "price": 101.3, "commission": 3.0}]
    t = fill_tca(fills, {"c": {"ref_price": 100.0, "as_of": str(idx[0].date())}}, opens, CostModel())
    r = t.iloc[0]
    assert r.gap_bps == pytest.approx(100.0) and r.exec_bps == pytest.approx(30.0)
    assert r.gap_bps + r.exec_bps == pytest.approx(r.shortfall_bps)


def test_ac_08_8_1_eta_recovered_from_fills():
    rng = np.random.default_rng(1)
    eta, fixed = 0.35, 3.0
    x = rng.uniform(0.5, 30, 500)
    df = pd.DataFrame({"x_impact": x, "exec_bps": eta * x + rng.normal(0, 2, 500), "commission_bps": fixed,
                       "gap_bps": 0.0, "total_bps": 0.0, "model_bps": fixed + 0.1 * x})  # model under-states impact
    assert abs(estimate_eta(df, fixed) - eta) / eta < 0.2
    s = tca_summary(df, CostModel(1.0, 2.0, 0.1))
    assert s["recalibrate"] and s["realised_model_ratio"] > 1.5


# ------------------------------------------------------------------ D7 decision-close sizing
def test_d7_shares_fixed_at_decision_close():
    idx = pd.bdate_range("2021-01-04", periods=5)
    c = pd.Series([100.0, 110.0, 110.0, 110.0, 110.0], idx)
    o = pd.Series([100.0, 120.0, 110.0, 110.0, 110.0], idx)  # gap up overnight into day 1
    df = pd.DataFrame({"date": idx, "symbol": "A", "open": o.values, "close": c.values, "high": 125.0, "low": 95.0,
                       "volume": 1e9, "adj_factor": 1.0})
    df["available_at"] = (df["date"] + pd.Timedelta(hours=21, minutes=15)).dt.tz_localize("UTC")
    p = Panel(df)
    t = pd.DataFrame({"A": [0.5, np.nan, np.nan, np.nan, np.nan]}, idx)
    cfg = dict(cost_model=ZERO_COST, max_participation=None, borrow_bps_annual=0.0)
    close_sized = run_backtest(p, t, BacktestConfig(**cfg, sizing="decision_close"))
    open_sized = run_backtest(p, t, BacktestConfig(**cfg, sizing="open"))
    assert close_sized.positions["A"].iloc[1] == 5000  # 0.5 × 1e6 / 100 (known at the decision)
    assert open_sized.positions["A"].iloc[1] == 4166  # 0.5 × 1e6 / 120 (needs tomorrow's open: not tradable live)


# ------------------------------------------------------------------ AC-08.7.1 parity replay (500 sessions)
def test_ac_08_7_1_backtest_live_parity_500_sessions(tmp_path):
    p = generate_panel(SyntheticConfig(n_assets=12, start="2015-01-01", end="2019-12-31", seed=5, n_delist=0,
                                       n_late_listing=0, split_prob=0.002))
    cfg = FundConfig(construction={"rebalance": "weekly", "max_weight": 0.2, "quantile": 0.25},
                     limits=RiskLimits(max_weight=0.3, max_gross=1.6, net_min=-0.3, net_max=0.3, max_order_notional_pct=0.5))
    start, end = p.dates[-500], p.dates[-1]
    rp = replay_live(cfg, p, start, end, state_dir=str(tmp_path / "replay"))
    bt, targets = backtest_for_replay(cfg, p, start, end)
    rep = parity_report(rp, bt, targets, start)
    assert rep["n_sessions"] == 500 and rep["n_decisions"] > 80
    assert rep["max_target_diff"] < 1e-9
    assert rep["daily_return_corr"] > 0.999
    assert abs(rep["cum_diff_bps"]) < 5
    adj = p.field("adj_factor").loc[start:end]
    assert (adj.diff().abs() > 0).any().any(), "fixture should include at least one split in the window"


# ------------------------------------------------------------------ promotion & qualification
def test_promotion_report_and_qualification(panel, tmp_path):
    cfg = _cfg(tmp_path)
    broker = PaperBroker(fill_mode="immediate")
    for d in panel.dates[-3:]:
        run_daily(cfg, panel, broker, d, **QUIET)
    ev = StateStore(cfg.state_dir).journal.events()
    rep = promotion_report(ev, Mode.PAPER, backtest_sharpe=1.0, cost_ratio=1.0)
    assert rep["sessions"] == 3 and not rep["eligible"] and rep["checks"]["sessions"] is False
    q = run_qualification(cfg, panel, lambda: PaperBroker(fill_mode="immediate"), real_state_dir=cfg.state_dir,
                          min_sessions=3)
    assert q["passed"], [c for c in q["checks"] if not c["ok"]]
    assert len(q["sha256"]) == 64 and q["n_checks"] == 5 + 20 + 4 + 1 + 1
