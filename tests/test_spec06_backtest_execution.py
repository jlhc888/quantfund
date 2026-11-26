"""SPEC-06 acceptance tests: engine semantics, OMS, pre-trade, journal, live runner."""

import json

import numpy as np
import pandas as pd
import pytest

from quantfund.backtest import BacktestConfig, run_backtest
from quantfund.core.config import DataConfig, FundConfig
from quantfund.costs import ZERO_COST, CostModel
from quantfund.data import Panel, SyntheticConfig, generate_panel
from quantfund.execution import (
    OMS,
    FifoLedger,
    InvalidTransition,
    Order,
    OrderState,
    PaperBroker,
    Side,
    check_orders,
    classify,
    client_order_id,
    reconcile_positions as reconcile,
    targets_to_orders,
)
from quantfund.live import run_daily
from quantfund.risk.killswitch import KillLevel, KillSwitch
from quantfund.risk.limits import RiskLimits

ZC = BacktestConfig(cost_model=ZERO_COST, fractional=True, borrow_bps_annual=0.0, max_participation=None,
                  sizing="open")  # legacy timing tests: exact open-sizing semantics


def _panel_from(open_, close):
    idx = open_.index
    df = []
    for s in open_.columns:
        df.append(pd.DataFrame({"date": idx, "symbol": s, "open": open_[s].values, "close": close[s].values,
                                "high": np.maximum(open_[s], close[s]).values * 1.01,
                                "low": np.minimum(open_[s], close[s]).values * 0.99,
                                "volume": 1e6, "adj_factor": 1.0}))
    d = pd.concat(df)
    d["available_at"] = (pd.to_datetime(d["date"]) + pd.Timedelta(hours=21, minutes=15)).dt.tz_localize("UTC")
    return Panel(d)


def test_ac_06_1_1_zero_targets_constant_equity(panel):
    t = pd.DataFrame(0.0, index=panel.dates, columns=panel.symbols)
    res = run_backtest(panel, t, ZC)
    assert np.allclose(res.equity, ZC.initial_capital)


def test_ac_06_1_2_no_lookahead_oracle():
    """A target based on day t's own close-to-close return must not earn that return."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=300)
    c = pd.DataFrame({"A": 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(300)))}, index=idx)
    o = c.shift(1).fillna(100.0) * np.exp(0.005 * rng.standard_normal((300, 1)))  # overnight gaps
    p = _panel_from(o, c)
    same_day = np.sign(c.pct_change()).fillna(0)  # known at close t
    res_known = run_backtest(p, same_day, ZC)
    # the honest strategy earns ~nothing (no persistence in the data)
    assert abs(res_known.returns.mean() * 252) < 0.5
    # Exact engine semantics: the weight decided at close k-1 (s) is only established at open k. The overnight
    # gap close_{k-1}->open_k is earned by the position held BEFORE that trade (decided at k-2).
    s = np.sign(c.pct_change().shift(-1))["A"].fillna(0)
    res = run_backtest(p, s.to_frame("A"), ZC)
    nav, shares, expected = 1e6, 0.0, [1e6]
    O, C = o["A"].to_numpy(), c["A"].to_numpy()
    for k in range(1, len(idx)):
        nav_open = nav + shares * (O[k] - C[k - 1])  # gap earned by shares held from the previous trade
        shares = s.iloc[k - 1] * nav_open / O[k]  # trade at the open on yesterday's decision
        nav = nav_open + shares * (C[k] - O[k])
        expected.append(nav)
    assert np.allclose(res.equity.to_numpy(), expected, rtol=1e-9)


def test_ac_06_1_3_full_allocation_tracks_open_to_close_then_close_to_close():
    idx = pd.bdate_range("2021-01-01", periods=10)
    c = pd.DataFrame({"A": np.linspace(100, 109, 10)}, index=idx)
    o = c - 0.5
    p = _panel_from(o, c)
    t = pd.DataFrame(np.nan, index=idx, columns=["A"])
    t.iloc[0] = 1.0
    res = run_backtest(p, t, ZC)
    eq = res.equity
    assert eq.iloc[0] == pytest.approx(1e6)
    assert eq.iloc[1] == pytest.approx(1e6 * c["A"].iloc[1] / o["A"].iloc[1])
    assert eq.iloc[-1] / eq.iloc[1] == pytest.approx(c["A"].iloc[-1] / c["A"].iloc[1])


def test_ac_06_1_4_costs_reduce_equity(panel):
    from quantfund.portfolio import ConstructionConfig, scores_to_weights
    from quantfund.signals import get_strategy

    s = get_strategy("momentum_12_1")(panel, {})
    w = scores_to_weights(s, panel.field("close", adjusted=True).pct_change(), ConstructionConfig())
    r1 = run_backtest(panel, w, BacktestConfig(cost_model=CostModel()))
    r2 = run_backtest(panel, w, BacktestConfig(cost_model=CostModel().scaled(2)))
    r0 = run_backtest(panel, w, BacktestConfig(cost_model=ZERO_COST))
    assert r0.equity.iloc[-1] > r1.equity.iloc[-1] > r2.equity.iloc[-1]
    assert r2.costs.sum() > r1.costs.sum() > 0
    assert (r1.gross_returns.sum() - r1.returns.sum()) > 0


def test_ac_06_1_5_accounting_identity_and_splits(panel):
    from quantfund.portfolio import ConstructionConfig, scores_to_weights
    from quantfund.signals import get_strategy

    s = get_strategy("low_vol")(panel, {})
    w = scores_to_weights(s, panel.field("close", adjusted=True).pct_change(),
                          ConstructionConfig(mode="long_only_topk", top_k=5, max_weight=0.25))
    res = run_backtest(panel, w, BacktestConfig())
    c = panel.field("close").reindex(columns=res.positions.columns).ffill().fillna(0)
    invested = (res.positions * c).sum(axis=1)
    cash = res.equity - invested
    assert np.isfinite(cash).all()
    # long-only at 100% target: share counts are fixed at the decision close (D7), so an overnight gap up plus
    # financed costs can push the weight sum slightly above 1 -- bounded by the gap, financed on margin
    assert (res.weights.sum(axis=1) <= 1.0 + 1e-2).all()
    assert (cash > -0.01 * res.equity).all()
    # no position ever changes except on trade, delist or split (adj_factor change) days
    chg = res.positions.diff().abs().sum(axis=1) > 0
    adj = panel.field("adj_factor").reindex(columns=res.positions.columns)
    split_days = (adj.diff().abs().sum(axis=1) > 0)
    assert set(res.positions.index[chg]) <= set(res.trades["date"]) | set(adj.index[split_days])


def test_delisted_positions_are_liquidated():
    panel = generate_panel(SyntheticConfig(n_assets=8, start="2016-01-01", end="2019-12-31", seed=21, n_delist=3,
                                           n_late_listing=0))
    syms = [s for s in panel.symbols if s != "BENCH"]
    t = pd.DataFrame(np.nan, index=panel.dates, columns=syms)
    t.iloc[0] = 1 / len(syms)
    res = run_backtest(panel, t, ZC)
    last = panel.field("close").apply(lambda s: s.last_valid_index())
    gone = [s for s in syms if last[s] < panel.dates[-1]]
    assert gone
    for s in gone:
        assert res.positions[s].iloc[-1] == 0
    assert (res.trades["kind"] == "delist").sum() == len(gone)


# ---------------------------------------------------------------- execution
def _order(qty=100, side=Side.BUY, sym="A", px=10.0, cid=None):
    return Order(cid or client_order_id("s", sym, "2024-01-02", str(qty) + side.value), sym, side, qty, ref_price=px)


def test_ac_06_3_oms_transitions():
    oms = OMS()
    m = oms.add(_order())
    m.submit(); m.ack(); m.fill(40, 10.0)
    assert m.state == OrderState.PARTIALLY_FILLED and m.remaining == 60
    m.request_cancel(); m.fill(60, 11.0)  # cancel/fill race
    assert m.state == OrderState.FILLED and m.avg_fill_price == pytest.approx(10.6)
    with pytest.raises(InvalidTransition):
        m.ack()
    m2 = oms.add(_order(cid="x2"))
    with pytest.raises(InvalidTransition):
        m2.fill(1, 10.0)  # fill before submit
    m2.submit(); m2.fill(100, 10.0)  # fill before ack is accepted
    assert m2.state == OrderState.FILLED
    m3 = oms.add(_order(cid="x3"))
    m3.submit(); m3.ack()
    with pytest.raises(InvalidTransition):
        m3.fill(101, 10.0)  # AC-06.3.2 overfill
    with pytest.raises(ValueError):
        oms.add(_order(cid="x3"))


def test_targets_to_orders_idempotent_ids_and_sells_first():
    o = targets_to_orders(pd.Series({"A": 0.1, "B": 0.0}), {"B": 100}, pd.Series({"A": 50.0, "B": 20.0}), 100_000,
                          "mom", "2024-01-02")
    assert [x.side for x in o] == [Side.SELL, Side.BUY]
    assert o[1].qty == 200
    o2 = targets_to_orders(pd.Series({"A": 0.1, "B": 0.0}), {"B": 100}, pd.Series({"A": 50.0, "B": 20.0}), 100_000,
                           "mom", "2024-01-02")
    assert [x.client_order_id for x in o] == [x.client_order_id for x in o2]


@pytest.mark.parametrize("order,positions,limits,kill,reason", [
    (_order(sym="R"), {}, RiskLimits(restricted=["R"]), KillLevel.CLEAR, "restricted_symbol"),
    (_order(qty=2000), {}, RiskLimits(), KillLevel.CLEAR, "order_notional_cap"),
    (_order(qty=900), {"A": 300}, RiskLimits(max_order_notional_pct=1.0), KillLevel.CLEAR, "max_weight"),
    (_order(qty=10), {}, RiskLimits(), KillLevel.PAUSE_SIGNALS, "kill_switch_PAUSE_SIGNALS"),
    (_order(qty=10), {}, RiskLimits(), KillLevel.FLATTEN, "kill_switch_FLATTEN_non_reducing"),
])
def test_ac_06_5_1_pretrade_rejections(order, positions, limits, kill, reason):
    res = check_orders([order], positions, pd.Series({"A": 10.0, "R": 10.0}), 100_000, limits, kill)
    assert not res[0].accepted and res[0].reason == reason


def test_ac_06_5_1_pretrade_accepts_clean_and_reducing_under_flatten():
    res = check_orders([_order(qty=100)], {}, pd.Series({"A": 10.0}), 100_000, RiskLimits())
    assert res[0].accepted
    red = check_orders([_order(qty=100, side=Side.SELL)], {"A": 100}, pd.Series({"A": 10.0}), 100_000, RiskLimits(),
                       KillLevel.FLATTEN)
    assert red[0].accepted
    dup = check_orders([_order(), _order()], {}, pd.Series({"A": 10.0}), 100_000, RiskLimits())
    assert dup[1].reason == "duplicate_client_order_id"


def test_ac_06_7_1_fifo_partial_close():
    L = FifoLedger()
    L.trade("A", 100, 10); L.trade("A", 100, 12)
    assert L.trade("A", -150, 14) == pytest.approx(500)
    assert L.position("A") == 50 and L.lots["A"][0].price == 12


def test_ac_06_7_2_fifo_reversal_and_short():
    L = FifoLedger()
    L.trade("A", 200, 10)
    L.trade("A", -250, 9)
    assert L.position("A") == -50 and L.realised_pnl == pytest.approx(-200)
    assert L.trade("A", 50, 8) == pytest.approx(50)


def test_reconcile_and_classify():
    assert reconcile({"A": 100}, {"A": 100}) == []
    assert reconcile({"A": 100}, {"A": 90, "B": 5})[0]["diff"] == -10
    orders = pd.DataFrame({"client_order_id": ["1", "2"], "symbol": ["A", "B"]})
    fills = pd.DataFrame({"client_order_id": ["1", "3"], "qty": [10, 5]})
    st = classify(orders, fills).set_index("client_order_id")["status"].to_dict()
    assert st == {"1": "matched", "2": "missed", "3": "override"}


# ---------------------------------------------------------------- live runner
@pytest.fixture()
def live_setup(tmp_path):
    cfg = FundConfig(state_dir=str(tmp_path / "state"), ledger_path=str(tmp_path / "ledger.jsonl"),
                     data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15),
                     construction={"rebalance": "daily", "max_weight": 0.2},
                     limits=RiskLimits(max_weight=0.25, max_order_notional_pct=0.3, net_min=-0.2, net_max=0.2))
    from quantfund.pipeline import load_panel

    panel = load_panel(cfg)
    broker = PaperBroker(cfg.initial_capital, state_path=tmp_path / "paper.json", fill_mode="immediate")
    return cfg, panel, broker


def test_ac_06_8_1_idempotent_and_trades(live_setup):
    cfg, panel, broker = live_setup
    d = panel.dates[-1]
    out = run_daily(cfg, panel, broker, d, printer=lambda *_: None)
    assert out.status == "traded" and out.detail["n_accepted"] > 0
    assert broker.positions()
    again = run_daily(cfg, panel, broker, d, printer=lambda *_: None)
    assert again.status == "skipped_already_logged"
    assert run_daily(cfg, panel, broker, "2019-12-28").status == "skipped_non_session"  # Saturday


def test_ac_06_8_2_killswitch_blocks_orders(live_setup):
    cfg, panel, broker = live_setup
    KillSwitch(f"{cfg.state_dir}/killswitch.json").trip(KillLevel.PAUSE_SIGNALS, "test")
    out = run_daily(cfg, panel, broker, panel.dates[-1], printer=lambda *_: None)
    assert out.status == "halted_preflight" and not broker.positions()
    rec = json.loads(open(f"{cfg.state_dir}/decisions.jsonl").read().splitlines()[-1])
    assert rec["status"] == "halted_preflight"


def test_ac_06_8_3_dry_run_writes_nothing(live_setup):
    cfg, panel, broker = live_setup
    out = run_daily(cfg, panel, broker, panel.dates[-1], dry_run=True, printer=lambda *_: None)
    assert out.status == "dry_run" and out.detail["orders"]
    assert not broker.positions()
    from pathlib import Path

    assert not (Path(cfg.state_dir) / "decisions.jsonl").exists()


def test_ac_06_8_4_notifier_failure_keeps_decision(live_setup):
    cfg, panel, broker = live_setup

    def boom(msg):
        raise RuntimeError("telegram down")

    out = run_daily(cfg, panel, broker, panel.dates[-1], notifier=boom, printer=lambda *_: None)
    assert out.status == "traded"
    assert open(f"{cfg.state_dir}/decisions.jsonl").read().strip()


def test_preflight_fails_on_stale_data_and_position_break(live_setup):
    cfg, panel, broker = live_setup
    stale = panel.between(end=panel.dates[-3])
    out = run_daily(cfg, stale, broker, panel.dates[-1], printer=lambda *_: None)
    assert out.status == "halted_preflight" and "data_fresh" in out.detail["preflight"]
    cfg2 = cfg.model_copy(update={"state_dir": cfg.state_dir + "_b"})
    run_daily(cfg2, panel, broker, panel.dates[-2], printer=lambda *_: None)
    broker._pos["S000"] = broker._pos.get("S000", 0) + 7  # out-of-band change at the broker
    out2 = run_daily(cfg2, panel, broker, panel.dates[-1], printer=lambda *_: None)
    assert out2.status == "halted_preflight" and "positions_reconcile" in out2.detail["preflight"]


def test_live_targets_match_backtest_targets(live_setup):
    """Parity (ML4T ch25): the live runner's targets equal the backtest's targets for the same date."""
    cfg, panel, broker = live_setup
    from quantfund.pipeline import compute_targets

    d = panel.dates[-1]
    bt_row = compute_targets(panel, cfg).loc[d].fillna(0)
    out = run_daily(cfg.model_copy(update={"overlay": cfg.overlay.model_copy(update={"risk_appetite": False,
                                                                                      "drawdown_ladder": False})}),
                    panel, broker, d, dry_run=True, printer=lambda *_: None)
    live = pd.Series(out.detail["targets"]).reindex(bt_row.index).fillna(0)
    assert np.allclose(live, bt_row.round(6), atol=1e-6)


def test_pretrade_basket_level_net_band():
    """Regression: a dollar-neutral basket from flat must pass even though its first legs alone breach net."""
    px = pd.Series({"A": 10.0, "B": 10.0, "C": 10.0, "D": 10.0})
    lim = RiskLimits(max_weight=0.1, net_min=-0.05, net_max=0.05, max_order_notional_pct=0.2)
    basket = [_order(800, Side.SELL, "A", cid="a"), _order(800, Side.SELL, "B", cid="b"),
              _order(800, Side.BUY, "C", cid="c"), _order(800, Side.BUY, "D", cid="d")]
    assert all(r.accepted for r in check_orders(basket, {}, px, 100_000, lim))
    lopsided = basket[2:]  # +16% net
    res = check_orders(lopsided, {}, px, 100_000, lim)
    assert {r.reason for r in res} == {"basket_net_band"}
    # when the basket breaches, risk-reducing orders still go through
    red = check_orders([_order(500, Side.SELL, "C", cid="r")] + lopsided, {"C": 500}, px, 100_000, lim)
    assert red[0].accepted and not any(r.accepted for r in red[1:])
