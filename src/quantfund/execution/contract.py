"""Broker contract checks (SPEC-08 AC-08.2.1). Every adapter — paper, shadow, and later IB/Alpaca — must pass all of
these before it may trade. Shared by the test suite and ``quantfund qualify``."""

from __future__ import annotations

from collections.abc import Callable

from quantfund.execution.broker import (
    Broker,
    BrokerOrder,
    IdentityMismatch,
    Mode,
    StaleSnapshot,
    UnsupportedCapability,
    checked_submit,
)
from quantfund.execution.orders import Order, Side


def broker_contract_checks(factory: Callable[[], Broker]) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def check(name: str, fn: Callable[[Broker], str | None]) -> None:
        b = factory()
        try:
            detail = fn(b) or ""
            out.append((name, True, detail))
        except AssertionError as e:
            out.append((name, False, str(e)))
        except Exception as e:  # unexpected failure is a contract failure
            out.append((name, False, repr(e)))

    def o(coid: str, qty: int = 10, side: Side = Side.BUY, otype: str = "MKT") -> Order:
        return Order(coid, "AAA", side, qty, order_type=otype, ref_price=10.0)

    def idempotent(b):
        a = checked_submit(b, o("c1"))
        again = b.submit(o("c1"))
        assert isinstance(a, BrokerOrder) and again.client_order_id == a.client_order_id
        assert sum(1 for x in [b.get_order("c1")] if x) == 1 and len([r for r in b.open_orders()]) <= 1

    def lookup_after_reconnect(b):
        checked_submit(b, o("c2"))
        b.disconnect()
        b.connect()
        assert b.get_order("c2") is not None, "get_order lost the order after reconnect"

    def mode_check(b):
        wrong = Mode.LIVE if b.mode != Mode.LIVE else Mode.PAPER
        try:
            b.assert_mode(wrong)
        except IdentityMismatch:
            b.assert_mode(b.mode)
            return f"mode={b.mode.value}"
        raise AssertionError(f"assert_mode({wrong.value}) did not raise")

    def stale_after_disconnect(b):
        b.disconnect()
        try:
            b.positions()
        except StaleSnapshot:
            b.connect()
            b.positions()
            return None
        raise AssertionError("positions() answered while disconnected")

    def capability_before_side_effect(b):
        try:
            b.submit(o("c3", otype="LMT"))
        except UnsupportedCapability:
            assert b.get_order("c3") is None, "unsupported order left a side effect"
            return None
        if "limit" in {c.value for c in b.capabilities()}:
            return "limit supported"
        raise AssertionError("unsupported order type accepted")

    for name, fn in [("idempotent_resubmit", idempotent), ("get_order_after_reconnect", lookup_after_reconnect),
                     ("assert_mode", mode_check), ("stale_snapshot_after_disconnect", stale_after_disconnect),
                     ("capability_checked_before_side_effect", capability_before_side_effect)]:
        check(name, fn)
    return out
