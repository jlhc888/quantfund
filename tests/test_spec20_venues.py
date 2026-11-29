"""SPEC-20: broker adapters for Interactive Brokers, Alpaca and moomoo, tested against in-process fake venues."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quantfund.core.config import FundConfig, VenueConfig
from quantfund.execution.broker import (
    BrokerDisconnected,
    BrokerRejected,
    IdentityMismatch,
    Mode,
    StaleSnapshot,
    UnsupportedCapability,
)
from quantfund.execution.contract import broker_contract_checks
from quantfund.execution.orders import Fill, Order, Side, targets_to_orders
from quantfund.execution.venues import base as B
from quantfund.execution.venues.fakes import SESSION_PRE_OPEN, SESSION_RTH, fake_adapter
from quantfund.execution.venues.reconcile import FlexClient, FlexError, eod_breaks, flex_fills

VENUES = ("alpaca", "ib", "moomoo")
KL = ZoneInfo("Asia/Kuala_Lumpur")


def o(coid="c1", sym="AAA", side=Side.BUY, qty=10, otype="MKT", limit=None, ref=100.0):
    return Order(coid, sym, side, qty, order_type=otype, limit_price=limit, ref_price=ref)


def venue_orders(venue, fake):
    """What the venue actually received: (our id, type, tif, limit)."""
    if venue == "alpaca":
        return [(x["client_order_id"], x["type"], x["time_in_force"], x["limit_price"]) for x in fake.orders.values()]
    if venue == "ib":
        return [(t.order.orderRef, t.order.orderType, t.order.tif, t.order.lmtPrice or None) for t in fake.trades()]
    return [(x["remark"], x["order_type"], x["time_in_force"], x["price"] if x["order_type"] == "NORMAL" else None)
            for x in fake.orders]


def fill(venue, fake, coid, qty, price, when=None):
    fake.fill(coid, qty, price, when)  # every fake has the same hook


# ---------------------------------------------------------------------------------------------------- contract
@pytest.mark.parametrize("venue", VENUES)
def test_ac_20_8_2_contract_suite_passes(venue):
    res = broker_contract_checks(lambda: fake_adapter(venue).adapter)
    assert all(ok for _, ok, _ in res), [r for r in res if not r[1]]


# ---------------------------------------------------------------------------------------------------- 20.1 shared
@pytest.mark.parametrize("venue", VENUES)
def test_ac_20_1_1_unresolvable_symbol_refused(venue):
    fv = fake_adapter(venue)
    if venue == "moomoo":
        with pytest.raises(BrokerRejected):
            fv.adapter.submit(o(sym="BAD SYM"))
    else:
        with pytest.raises(BrokerRejected, match="0 instruments"):
            fv.adapter.submit(o(sym="ZZZZ"))
    assert venue_orders(venue, fv.fake) == []


def test_ac_20_1_1_and_3_validation_rules():
    ok = B.Instrument("1", "AAA")
    assert B.VenueMap.validate("AAA", [ok]) is ok
    with pytest.raises(BrokerRejected, match="2 instruments"):
        B.VenueMap.validate("AAA", [ok, B.Instrument("2", "AAA")])
    with pytest.raises(BrokerRejected, match="out of scope"):
        B.VenueMap.validate("AAA", [B.Instrument("1", "AAA", sec_type="OPT")])
    with pytest.raises(BrokerRejected, match="USD only"):
        B.VenueMap.validate("AAA", [B.Instrument("1", "AAA", currency="EUR")])
    with pytest.raises(BrokerRejected, match="multiplier"):
        B.VenueMap.validate("AAA", [B.Instrument("1", "AAA", multiplier=100)])


def test_ac_20_1_2_positions_keyed_by_venue_id():
    fv = fake_adapter("ib")
    fv.fake.add_position(1000, "AAA", 50)  # the stock (conId 1000)
    assert fv.adapter.positions() == {"AAA": 50}
    fv.fake.add_position(5555, "AAA", 2, sec_type="OPT")  # an option on the same underlying: a different conId
    with pytest.raises(B.UnmappedPosition, match="5555"):
        fv.adapter.positions()


@pytest.mark.parametrize("venue", VENUES)
def test_ac_20_1_4_order_mapping(venue):
    fv = fake_adapter(venue)
    ad = fv.adapter
    ad.submit(o("lmt", otype="LMT", limit=10.123))
    if venue == "moomoo":  # RTH clock: market orders go out as MARKET; MOO/MOC do not exist
        ad.submit(o("mkt"))
        with pytest.raises(UnsupportedCapability):
            ad.submit(o("moc", otype="MOC"))
        got = dict((r[0], r[1:]) for r in venue_orders(venue, fv.fake))
        assert got == {"lmt": ("NORMAL", "DAY", 10.12), "mkt": ("MARKET", "DAY", None)}
        return
    ad.submit(o("moo"))  # pre-open clock: a market order executes at the open
    ad.submit(o("moc", otype="MOC"))
    fv.clock["now"] = SESSION_RTH
    ad.submit(o("mkt"))
    got = dict((r[0], r[1:]) for r in venue_orders(venue, fv.fake))
    if venue == "alpaca":
        assert got == {"lmt": ("limit", "day", "10.12"), "moo": ("market", "opg", None),
                       "moc": ("market", "cls", None), "mkt": ("market", "day", None)}
    else:
        assert got == {"lmt": ("LMT", "DAY", 10.12), "moo": ("MKT", "OPG", None), "moc": ("MOC", "DAY", None),
                       "mkt": ("MKT", "DAY", None)}


@pytest.mark.parametrize("venue", VENUES)
def test_ac_20_1_5_zero_or_fractional_quantity_never_sent(venue):
    fv = fake_adapter(venue)
    for bad in (0, -3):
        with pytest.raises(BrokerRejected, match="whole shares"):
            fv.adapter.submit(o(qty=bad))
    sized = targets_to_orders(pd.Series({"AAA": 0.0001}), {}, pd.Series({"AAA": 500.0}), 100_000, "s", "2026-12-01")
    assert sized == []  # a 0-share sizing result never becomes an order
    assert venue_orders(venue, fv.fake) == []


def test_ac_20_1_6_dates_are_new_york_sessions_whatever_the_machine_zone():
    kl_after_ny_close = datetime(2026, 12, 2, 6, 0, tzinfo=KL)  # 1 Dec 17:00 in New York
    assert B.ny_session(kl_after_ny_close) == "2026-12-01"
    assert not B.in_regular_hours(kl_after_ny_close)
    assert B.in_regular_hours(datetime(2026, 12, 1, 23, 0, tzinfo=KL))  # 10:00 New York
    assert not B.in_regular_hours(datetime(2026, 12, 25, 23, 0, tzinfo=KL))  # Christmas: no session
    with pytest.raises(ValueError):
        B.ny_session(datetime(2026, 12, 1, 12, 0))  # naive times are refused


@pytest.mark.parametrize("venue", VENUES)
def test_ac_20_1_7_our_id_travels_and_survives_a_crash(venue, tmp_path):
    fv = fake_adapter(venue, state_dir=tmp_path)
    fv.adapter.submit(o("crash1"))
    assert [r[0] for r in venue_orders(venue, fv.fake)] == ["crash1"]
    # a new process (fresh adapter, empty memory) after a crash between submit and answer
    from quantfund.execution.venues.base import VenueAdapter

    fresh = VenueAdapter(fv.adapter.transport, fv.adapter.mode, fv.adapter.account_id, tmp_path,
                         open_style=fv.adapter.open_style, clock=fv.adapter.clock)
    fresh.connect()
    rec = fresh.get_order("crash1")
    assert rec is not None and rec.symbol == "AAA" and rec.signed_qty == 10
    again = fresh.submit(o("crash1"))
    assert again.client_order_id == "crash1"
    assert len(venue_orders(venue, fv.fake)) == 1  # nothing placed twice


@pytest.mark.parametrize("venue", ("alpaca", "ib"))
def test_ac_20_1_8_fills_while_disconnected_are_found(venue):
    fv = fake_adapter(venue)
    fv.adapter.submit(o("f1"))
    fv.adapter.disconnect()
    fill(venue, fv.fake, "f1", 10, 101.5, SESSION_RTH)  # the open happens while we are away
    fv.adapter.connect()
    fills = fv.adapter.fills()
    assert [(f.client_order_id, f.symbol, f.qty, f.price) for f in fills] == [("f1", "AAA", 10, 101.5)]
    assert fv.adapter.get_order("f1").state == "FILLED"


def test_ac_20_1_8_ib_correction_replaces_original():
    fv = fake_adapter("ib")
    fv.adapter.submit(o("corr"))
    xid = fv.fake.fill("corr", 10, 101.0, SESSION_RTH)
    fv.fake.correct(xid, 100.9)
    fills = fv.adapter.fills()
    assert len(fills) == 1 and fills[0].price == 100.9


@pytest.mark.parametrize("venue", VENUES)
def test_ac_20_1_9_cancel_true_only_when_confirmed(venue):
    fv = fake_adapter(venue)
    fv.adapter.submit(o("k1", otype="LMT", limit=90))
    fv.adapter.submit(o("k2", otype="LMT", limit=90))
    assert fv.adapter.cancel("k1") is True
    assert fv.adapter.get_order("k1").state == "CANCELED"
    fv.fake.cancel_effective = False  # the venue never confirms
    assert fv.adapter.cancel("k2") is False
    assert not hasattr(fv.adapter, "modify") and not hasattr(fv.adapter, "replace")


def test_ac_20_1_10_non_usd_base_converted_with_venue_rate():
    fv = fake_adapter("ib", base="AUD", net_liq=100_000.0, usd_rate=0.66667)  # 1 AUD = 0.66667 USD
    nav = fv.adapter.nav()
    assert nav == pytest.approx(66_667, rel=1e-4)
    orders = targets_to_orders(pd.Series({"AAA": 0.35}), {}, pd.Series({"AAA": 100.0}), nav, "s", "2026-12-01")
    assert orders[0].qty == 233  # Omega sized this to 350
    with pytest.raises(B.CurrencyError, match="no USD rate"):
        fake_adapter("ib", base="AUD", net_liq=100_000.0, usd_rate=None)


def test_ac_20_1_11_third_currency_is_a_break():
    with pytest.raises(B.CurrencyError, match="third currency"):
        fake_adapter("ib", extra_cash={"EUR": 250.0})


@pytest.mark.parametrize("venue", ("alpaca", "ib"))
def test_ac_20_1_12_fills_carry_currency_and_old_journals_load(venue):
    fv = fake_adapter(venue)
    fv.adapter.submit(o("cc"))
    fill(venue, fv.fake, "cc", 10, 100.0, SESSION_RTH)
    f = fv.adapter.fills()[0]
    assert (f.currency, f.commission_currency, f.venue) == ("USD", "USD", venue)
    old = {"client_order_id": "x", "symbol": "AAA", "qty": 1, "price": 1.0, "commission": 0.0, "time": "t"}
    assert Fill(**old).currency == "USD" and asdict(Fill(**old))["venue"] == ""


@pytest.mark.parametrize("venue", VENUES)
def test_ac_20_1_13_answer_from_a_dropped_session_is_discarded(venue):
    fv = fake_adapter(venue)
    ad = fv.adapter
    real_place = ad.transport.place

    def place_then_drop(spec):
        out = real_place(spec)
        ad.disconnect()  # the session ends while the request is in flight
        return out

    ad.transport.place = place_then_drop
    with pytest.raises(BrokerDisconnected, match="discarded"):
        ad.submit(o("drop"))
    with pytest.raises(StaleSnapshot):
        ad.positions()


def test_shorts_refused_unless_enabled_and_borrowable():
    fv = fake_adapter("alpaca")
    with pytest.raises(UnsupportedCapability, match="short"):
        fv.adapter.submit(o("s1", side=Side.SELL))
    fv = fake_adapter("alpaca", allow_short=True)
    fv.fake.assets["BBB"]["borrow_status"] = "hard_to_borrow"
    with pytest.raises(BrokerRejected, match="borrow"):
        fv.adapter.submit(o("s2", sym="BBB", side=Side.SELL))
    fv.adapter.submit(o("s3", side=Side.SELL))  # easy to borrow: allowed
    fv = fake_adapter("ib", allow_short=True)
    with pytest.raises(BrokerRejected, match="borrow"):  # IB borrow availability unknown: refused
        fv.adapter.submit(o("s4", side=Side.SELL))


# ---------------------------------------------------------------------------------------------------- 20.3 IB
def test_ac_20_3_1_stale_until_snapshot():
    from quantfund.execution.venues.base import VenueAdapter
    from quantfund.execution.venues.fakes import FakeIB, fake_ib_lib
    from quantfund.execution.venues.ib import IBTransport

    fake = FakeIB()
    ad = VenueAdapter(IBTransport(fake.account, port=4002, ib=fake, lib=fake_ib_lib), Mode.PAPER, fake.account)
    for call in (ad.positions, ad.open_orders, ad.account):
        with pytest.raises(StaleSnapshot):
            call()
    ad.connect()
    assert ad.positions() == {}


def test_ac_20_3_2_connectivity_lost_and_restored():
    fv = fake_adapter("ib")
    fv.fake.error(1100)
    with pytest.raises(StaleSnapshot):
        fv.adapter.positions()
    fv.fake.error(1102)
    before = fv.fake.calls.count("connect")
    calls = []
    real = fv.adapter._snapshot
    fv.adapter._snapshot = lambda: (calls.append(1), real())[1]
    fv.adapter.submit(o("after1102"))
    assert calls == [1] and fv.fake.calls.count("connect") == before  # resynced before the submit


def test_ac_20_3_3_identity():
    fv = fake_adapter("ib")
    with pytest.raises(IdentityMismatch):
        fv.adapter.assert_mode(Mode.LIVE)
    from quantfund.execution.venues.base import VenueAdapter
    from quantfund.execution.venues.fakes import FakeIB, fake_ib_lib
    from quantfund.execution.venues.ib import IBTransport

    fake = FakeIB(account="DU999")
    t = IBTransport("DU999", port=4001, ib=fake, lib=fake_ib_lib)  # live port, paper account
    with pytest.raises(IdentityMismatch, match="looks paper"):
        VenueAdapter(t, Mode.LIVE, "DU999").connect()
    t = IBTransport("DU999", port=4002, ib=fake, lib=fake_ib_lib)
    with pytest.raises(IdentityMismatch, match="not among"):
        VenueAdapter(t, Mode.PAPER, "DU000").connect()


# ---------------------------------------------------------------------------------------------------- 20.4 Alpaca
def test_ac_20_4_1_alpaca_identity():
    from quantfund.execution.venues.alpaca import PAPER_URL, AlpacaTransport
    from quantfund.execution.venues.base import VenueAdapter
    from quantfund.execution.venues.fakes import FakeAlpacaHTTP

    fake = FakeAlpacaHTTP()
    fake.fail_next = [401]  # live keys against the paper URL
    with pytest.raises(IdentityMismatch):
        VenueAdapter(AlpacaTransport(fake, PAPER_URL, sleep=lambda s: None), Mode.PAPER, "PA123").connect()
    with pytest.raises(IdentityMismatch, match="not among"):
        VenueAdapter(AlpacaTransport(FakeAlpacaHTTP(), PAPER_URL), Mode.PAPER, "PA999").connect()
    blocked = FakeAlpacaHTTP()
    blocked.account["trading_blocked"] = True
    with pytest.raises(IdentityMismatch, match="trading_blocked"):
        VenueAdapter(AlpacaTransport(blocked, PAPER_URL), Mode.PAPER, "PA123").connect()
    with pytest.raises(IdentityMismatch, match="reports paper"):
        VenueAdapter(AlpacaTransport(FakeAlpacaHTTP(), PAPER_URL), Mode.LIVE, "PA123").connect()


def test_ac_20_4_2_auction_cutoff_and_expiry():
    fv = fake_adapter("alpaca", now=datetime(2026, 12, 1, 14, 29, tzinfo=UTC))  # 09:29 New York
    with pytest.raises(BrokerRejected, match="09:28"):
        fv.adapter.submit(o("late"))
    assert fv.fake.orders == {}
    fv = fake_adapter("alpaca")
    fv.adapter.submit(o("opg"))
    fv.fake.expire_open_auction()
    assert fv.adapter.get_order("opg").state == "EXPIRED"


def test_ac_20_4_3_unknown_status_halts():
    fv = fake_adapter("alpaca")
    fv.adapter.submit(o("h1"))
    next(iter(fv.fake.orders.values()))["status"] = "held"
    with pytest.raises(B.VenueStateError, match="held"):
        fv.adapter.get_order("h1")


def test_alpaca_retries_429_then_succeeds():
    fv = fake_adapter("alpaca")
    fv.fake.fail_next = [429, 503]
    assert fv.adapter.account().nav == 100_000.0


# ---------------------------------------------------------------------------------------------------- 20.5 moomoo
def test_ac_20_5_1_environment_always_explicit():
    fv = fake_adapter("moomoo")
    fv.adapter.submit(o("m1"))
    fv.adapter.fills()
    fv.adapter.cancel("m1")
    assert fv.fake.calls and all("trd_env" in kw and "acc_id" in kw for _, kw in fv.fake.calls)
    assert {kw["trd_env"] for _, kw in fv.fake.calls} == {"SIMULATE"}
    from quantfund.execution.venues.fakes import fake_moomoo_lib
    from quantfund.execution.venues.moomoo import MoomooTransport

    with pytest.raises(IdentityMismatch, match="acc_id"):
        MoomooTransport("", Mode.PAPER, lib=fake_moomoo_lib)
    with pytest.raises(IdentityMismatch):
        MoomooTransport("123", Mode.SHADOW, lib=fake_moomoo_lib)


def test_ac_20_5_2_paper_fills_derived_live_from_deals():
    fv = fake_adapter("moomoo")
    fv.adapter.submit(o("d1"))
    fv.fake.fill("d1", 4, 100.0)
    assert fv.adapter.fills() == []  # partially filled: no derived fill until the order closes
    fv.fake.fill("d1", 6, 101.0)
    f = fv.adapter.fills()
    assert len(f) == 1 and f[0].qty == 10 and f[0].venue == "moomoo:derived"
    live = fake_adapter("moomoo", mode=Mode.LIVE)
    live.adapter.submit(o("d2"))
    live.fake.fill("d2", 10, 100.0)
    f = live.adapter.fills()
    assert [(x.client_order_id, x.qty, x.venue) for x in f] == [("d2", 10, "moomoo")]


def test_ac_20_5_3_rate_limits():
    t = {"now": 0.0}
    stamps = []

    def sleep(s):
        t["now"] += s

    lim = B.RateLimiter(14, 30.0, 0.05, clock=lambda: t["now"], sleep=sleep)
    for _ in range(20):
        lim.wait()
        stamps.append(t["now"])
    assert all(b - a >= 0.02 - 1e-9 for a, b in zip(stamps, stamps[1:]))
    assert all(sum(1 for s in stamps if w <= s < w + 30) <= 15 for w in stamps)


def test_ac_20_5_4_open_substitute_explicit_and_measured():
    from quantfund.execution.venues.factory import make_broker

    cfg = FundConfig(execution={"venue": VenueConfig(broker="moomoo", account="281756", open_style="moo")})
    with pytest.raises(IdentityMismatch, match="after_open"):
        make_broker(cfg)
    pre = fake_adapter("moomoo", now=SESSION_PRE_OPEN, open_style="after_open")
    with pytest.raises(BrokerRejected, match="regular hours"):
        pre.adapter.submit(o("early"))
    moo = fake_adapter("moomoo", now=SESSION_PRE_OPEN, open_style="moo")
    with pytest.raises(UnsupportedCapability, match="MOO"):
        moo.adapter.submit(o("moo"))
    fv = fake_adapter("moomoo")  # 10:00 New York, after_open
    fv.adapter.submit(o("ao", ref=100.0))
    fv.fake.fill("ao", 10, 100.6)
    f = fv.adapter.fills()[0]
    from quantfund.costs.models import CostModel
    from quantfund.execution.tca import fill_tca

    opens = pd.DataFrame({"AAA": [100.0]}, index=[pd.Timestamp("2026-12-01")])
    tca = fill_tca([{"coid": f.client_order_id, "symbol": "AAA", "qty": f.qty, "price": f.price, "commission": 0.0}],
                   {"ao": {"ref_price": 100.0, "as_of": "2026-11-30"}}, opens, CostModel())
    assert tca.iloc[0]["exec_bps"] == pytest.approx(60.0)  # 0.6% after the official open, measured not hidden


# ---------------------------------------------------------------------------------------------------- 20.6 recon
def test_ac_20_6_1_end_of_day_breaks():
    vf = [Fill("a", "AAA", 10, 1.0, 0.0, "t"), Fill("b", "BBB", -5, 1.0, 0.0, "t")]
    jf = [{"coid": "a", "qty": 10}, {"coid": "c", "qty": 3}]
    br = eod_breaks(vf, jf, {"AAA": 10, "BBB": -5}, {"AAA": 10})
    assert any("b qty -5 is missing from the journal" in x for x in br)
    assert any("c qty 3 is missing from the venue" in x for x in br)
    assert any("position BBB" in x for x in br)
    assert eod_breaks(vf[:1], jf[:1], {"AAA": 10}, {"AAA": 10}) == []


FLEX_OK = b"""<FlexStatementResponse><Status>Success</Status><ReferenceCode>42</ReferenceCode>
<Url>https://ndcdyn.example/GetStatement</Url></FlexStatementResponse>"""
FLEX_WAIT = b"""<FlexStatementResponse><Status>Warn</Status><ErrorCode>1019</ErrorCode>
<ErrorMessage>Statement generation in progress</ErrorMessage></FlexStatementResponse>"""


def test_ac_20_6_2_flex_bounded_and_fields_required():
    c = FlexClient("SECRET123", "q1", get=lambda url: FLEX_OK if "SendRequest" in url else FLEX_WAIT,
                   sleep=lambda s: None, max_polls=3)
    with pytest.raises(FlexError, match="not ready after 3"):
        c.download()
    assert c.requested and not any("SECRET123" in u for u in c.requested)
    bad = b'<FlexQueryResponse><Trades><Trade symbol="AAA" quantity="10" tradePrice="1"/></Trades></FlexQueryResponse>'
    with pytest.raises(FlexError, match="fxRateToBase"):
        flex_fills(bad)
    good = (b'<FlexQueryResponse><Trades><Trade symbol="AAA" quantity="-10" buySell="SELL" tradePrice="1.5" '
            b'currency="USD" fxRateToBase="1" orderReference="c9" tradeDate="20261201" ibCommission="-1"/>'
            b'</Trades></FlexQueryResponse>')
    f = flex_fills(good, "2026-12-01")
    assert [(x.client_order_id, x.qty, x.commission, x.venue) for x in f] == [("c9", -10, 1.0, "ib:flex")]


# ---------------------------------------------------------------------------------------------------- config
def test_existing_config_hashes_unchanged_and_venue_changes_hash():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert FundConfig().config_hash() == "5084a4365c503c69"
    assert FundConfig.load(root / "configs" / "momentum.yaml").config_hash() == "1f0ad222bbe1ec4d"
    with_venue = FundConfig(execution={"venue": VenueConfig(broker="alpaca")})
    assert with_venue.config_hash() != FundConfig().config_hash()
    from quantfund.core.hashing import stable_hash
    from quantfund.research.ledger import Trial

    cfg = FundConfig()  # a trial stores the dump: its hash must equal the config's (locks compare them)
    assert "venue" not in cfg.model_dump()["execution"]
    assert Trial("f", "h", cfg.model_dump(), {}).config_hash == cfg.config_hash() == stable_hash(cfg.model_dump())
    assert FundConfig.model_validate(with_venue.model_dump()).execution.venue.broker == "alpaca"


def test_factory_builds_adapter_with_injected_transport(tmp_path):
    from quantfund.execution.venues.alpaca import PAPER_URL, AlpacaTransport
    from quantfund.execution.venues.factory import make_broker
    from quantfund.execution.venues.fakes import FakeAlpacaHTTP

    assert make_broker(FundConfig()) is None
    cfg = FundConfig(state_dir=str(tmp_path), execution={"venue": VenueConfig(broker="alpaca", account="PA123")})
    b = make_broker(cfg, transport=AlpacaTransport(FakeAlpacaHTTP(), PAPER_URL))
    b.clock = lambda: SESSION_PRE_OPEN
    b.connect()
    b.submit(o("fx1"))
    assert (tmp_path / "venue_instruments.json").exists()
    assert [x["client_order_id"] for x in b.transport.http.orders.values()] == ["fx1"]
    with pytest.raises(IdentityMismatch, match="QF_ALPACA_KEY_ID"):
        make_broker(cfg, env={})
