"""Shared adapter framework for real brokers (SPEC-20 §20.1).

A ``VenueAdapter`` implements the ``Broker`` protocol around a small per-venue ``Transport`` (the only part that does
I/O). Every rule that must hold on every venue lives here, once: identity, the venue symbol map, the order mapping
and capability check before any side effect, whole-share quantities, idempotency on our client order id, fills
re-read on connect with corrections replacing originals, confirmed cancels only, base-currency conversion,
third-currency breaks, and answers from a dropped session never reaching a new one.

The adapter adds no trading logic: sizing, risk and timing stay in the layers above it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from datetime import time as dtime
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

from quantfund.core.calendar import is_session
from quantfund.core.persist import AtomicJSON
from quantfund.execution.broker import (
    CLOSED_STATES,
    OPEN_STATES,
    AccountSnapshot,
    BrokerDisconnected,
    BrokerError,
    BrokerOrder,
    BrokerRejected,
    Capability,
    IdentityMismatch,
    Mode,
    StaleSnapshot,
    UnsupportedCapability,
)
from quantfund.execution.orders import Fill, Order, Side

NY = ZoneInfo("America/New_York")
KIND_CAPABILITY = {"MOO": Capability.MOO, "MKT": Capability.MARKET, "LMT": Capability.LIMIT, "MOC": Capability.MOC}


class UnmappedPosition(BrokerError):
    """The venue holds something we do not map to a strategy symbol: a reconciliation break, never ignored."""


class CurrencyError(BrokerError):
    """A value the adapter cannot express in USD with the venue's own rate, or a third-currency balance."""


class VenueStateError(BrokerError):
    """The venue reported an order status outside the mapping: halt rather than guess."""


# ---------------------------------------------------------------------------------------------------- clock
def ny_now(now: datetime) -> datetime:
    """The wall clock in New York, whatever zone the machine (or ``now``) is in."""
    if now.tzinfo is None:
        raise ValueError("naive datetime: venues always work with tz-aware times")
    return now.astimezone(NY)


def ny_session(now: datetime) -> str:
    """The NYSE date for ``now`` (the New York calendar date), never the machine's local date (AC-20.1.6)."""
    return ny_now(now).date().isoformat()


def session_bounds_utc(session: str) -> tuple[str, str]:
    """UTC ISO bounds of one New York calendar day."""
    from datetime import timedelta

    start = datetime.fromisoformat(session).replace(tzinfo=NY)
    return start.astimezone(UTC).isoformat(), (start + timedelta(days=1)).astimezone(UTC).isoformat()


def in_regular_hours(now: datetime) -> bool:
    t = ny_now(now)
    return bool(is_session(t.date().isoformat())) and dtime(9, 30) <= t.time() < dtime(16, 0)


# ---------------------------------------------------------------------------------------------------- data
@dataclass(frozen=True)
class Instrument:
    venue_id: str  # IB conId, Alpaca asset_id, moomoo code
    symbol: str
    sec_type: str = "STK"
    currency: str = "USD"
    multiplier: float = 1.0
    min_tick: float | None = None
    shortable: bool | None = None  # None = unknown: shorts are refused
    code: str = ""  # what the venue's order call takes (moomoo "US.AAPL"); defaults to symbol


@dataclass(frozen=True)
class OrderSpec:
    client_id: str
    instrument: Instrument
    side: Side
    qty: int
    kind: str  # MOO | MKT | LMT | MOC
    limit_price: float | None = None
    ref_price: float = 0.0


@dataclass
class VenueOrder:
    client_id: str
    venue_order_id: str
    venue_id: str
    signed_qty: int
    state: str  # one of our states (OPEN_STATES / CLOSED_STATES), mapped by the transport
    filled_qty: int = 0  # signed
    avg_price: float | None = None
    kind: str = "MKT"
    tif: str = "DAY"
    limit_price: float | None = None
    submitted_at: str = ""
    updated: str = ""
    raw_status: str = ""


@dataclass(frozen=True)
class VenueFill:
    group: str  # the execution's identity across corrections
    revision: int  # a later revision replaces an earlier one
    venue_order_id: str
    venue_id: str
    qty: int  # signed
    price: float
    time: str  # ISO UTC
    client_id: str = ""
    commission: float = 0.0
    commission_currency: str = "USD"
    currency: str = "USD"
    derived: bool = False  # built from order status because the venue has no fill query (moomoo paper)


@dataclass(frozen=True)
class VenuePosition:
    venue_id: str
    qty: int
    currency: str = "USD"
    symbol_hint: str = ""


@dataclass(frozen=True)
class VenueAccount:
    account_id: str
    currency: str  # the currency nav/cash/buying_power are expressed in
    nav: float
    cash: float
    buying_power: float
    usd_per_unit: float | None = None  # USD per 1 unit of ``currency``; None = the venue gave no rate
    cash_by_currency: dict[str, float] = field(default_factory=dict)


class Transport(Protocol):
    """The per-venue I/O surface. Every method may raise ``BrokerDisconnected``; none returns stale data silently."""

    venue: str

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def is_connected(self) -> bool: ...
    def environment(self) -> Mode: ...
    def accounts(self) -> list[str]: ...
    def capabilities(self) -> frozenset[Capability]: ...
    def account(self) -> VenueAccount: ...
    def positions(self) -> list[VenuePosition]: ...
    def orders(self) -> list[VenueOrder]: ...
    def find_order(self, client_id: str) -> VenueOrder | None: ...
    def place(self, spec: OrderSpec) -> VenueOrder: ...
    def cancel(self, order: VenueOrder) -> bool: ...
    def fills(self, since: str | None = None) -> list[VenueFill]: ...
    def resolve(self, symbol: str) -> list[Instrument]: ...


# ---------------------------------------------------------------------------------------------------- helpers
class RateLimiter:
    """At most ``max_calls`` per ``per_seconds`` and at least ``min_interval`` apart; waits, never busy-loops."""

    def __init__(self, max_calls: int, per_seconds: float, min_interval: float = 0.0,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.max_calls, self.per, self.min_interval = max_calls, per_seconds, min_interval
        self.clock, self.sleep = clock, sleep
        self.calls: list[float] = []

    def wait(self) -> None:
        now = self.clock()
        self.calls = [t for t in self.calls if now - t < self.per]
        delay = 0.0
        if self.calls and now - self.calls[-1] < self.min_interval:
            delay = self.min_interval - (now - self.calls[-1])
        if len(self.calls) >= self.max_calls:
            delay = max(delay, self.per - (now - self.calls[0]))
        if delay > 0:
            self.sleep(delay)
            now = self.clock()
            self.calls = [t for t in self.calls if now - t < self.per]
        self.calls.append(now)


def round_to_tick(price: float, tick: float | None) -> float:
    """US equities: $0.01 at or above $1.00, $0.0001 below, unless the venue gives a tick."""
    tick = tick or (0.01 if price >= 1.0 else 0.0001)
    steps = round(price / tick)
    out = round(steps * tick, 10)
    if out <= 0 or not math.isfinite(out):
        raise BrokerRejected(f"limit price {price} does not round to a positive tick of {tick}")
    return out


class VenueMap:
    """Our symbols ↔ the venue's instrument ids, validated and persisted (``<state_dir>/venue_instruments.json``).

    A symbol is qualified once through the transport: exactly one stock in USD with multiplier 1, else refused."""

    FILE = "venue_instruments.json"

    def __init__(self, venue: str, state_dir: str | Path | None = None):
        self.venue = venue
        self.store = AtomicJSON(Path(state_dir) / self.FILE) if state_dir else None
        self.by_symbol: dict[str, Instrument] = {}
        if self.store and (got := self.store.load()):
            for sym, d in (got[0].get(venue) or {}).items():
                self.by_symbol[sym] = Instrument(**d)

    @property
    def by_venue_id(self) -> dict[str, Instrument]:
        return {i.venue_id: i for i in self.by_symbol.values()}

    def _save(self) -> None:
        if not self.store:
            return
        cur = (self.store.load() or ({}, 0))[0]
        cur[self.venue] = {s: vars(i) | {} for s, i in sorted(self.by_symbol.items())}
        self.store.save(cur)

    @staticmethod
    def validate(symbol: str, found: list[Instrument]) -> Instrument:
        """AC-20.1.1 / AC-20.1.3: exactly one US stock or ETF in USD with multiplier 1."""
        if len(found) != 1:
            raise BrokerRejected(f"{symbol}: the venue returned {len(found)} instruments (need exactly one)")
        i = found[0]
        if i.sec_type not in ("STK", "ETF"):
            raise BrokerRejected(f"{symbol}: instrument type {i.sec_type} is out of scope (stocks and ETFs only)")
        if i.currency != "USD":
            raise BrokerRejected(f"{symbol}: instrument currency {i.currency} (USD only)")
        if float(i.multiplier or 1) != 1.0:
            raise BrokerRejected(f"{symbol}: multiplier {i.multiplier} != 1 (no options or futures)")
        return i

    def resolve(self, symbol: str, transport: Transport) -> Instrument:
        if symbol in self.by_symbol:
            return self.by_symbol[symbol]
        inst = self.validate(symbol, transport.resolve(symbol))
        self.by_symbol[symbol] = inst
        self._save()
        return inst


# ---------------------------------------------------------------------------------------------------- adapter
class VenueAdapter:
    """``Broker`` over a ``Transport``. One instance per process and account."""

    def __init__(self, transport: Transport, mode: Mode, account_id: str, state_dir: str | Path | None = None,
                 open_style: str = "moo", allow_short: bool = False, max_order_notional: float | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)):
        if not account_id:
            raise IdentityMismatch("no expected account id configured (execution.venue.account or the environment)")
        self.transport, self.mode, self.account_id = transport, Mode(mode), account_id
        self.venue = transport.venue
        self.map = VenueMap(self.venue, state_dir)
        self.open_style, self.allow_short, self.max_order_notional = open_style, allow_short, max_order_notional
        self.clock = clock
        self._stale = True
        self._epoch = 0  # bumped on every disconnect: answers from an older epoch are discarded (AC-20.1.13)
        self._orders: dict[str, BrokerOrder] = {}
        self._venue_to_client: dict[str, str] = {}
        self._cancel_requested: set[str] = set()
        self._positions: dict[str, int] = {}
        self._account: AccountSnapshot | None = None
        self.connected = False

    # ------------------------------------------------------------------------------------------- session
    def _guard(self, fn: Callable, *a, **k):
        """Run a transport call; if the session dropped while it ran, its answer is discarded."""
        epoch = self._epoch
        out = fn(*a, **k)
        if epoch != self._epoch or not self.connected:
            raise BrokerDisconnected(f"{self.venue}: session ended while the request was in flight; answer discarded")
        return out

    def connect(self) -> None:
        self.transport.connect()
        self.connected = True
        try:
            self._check_identity()
            self._snapshot()
        except Exception:
            self._stale = True
            raise

    def disconnect(self) -> None:
        self._epoch += 1
        self.connected, self._stale = False, True
        try:
            self.transport.disconnect()
        finally:
            self._orders.clear()  # rebuilt from the venue on the next connect

    def is_connected(self) -> bool:
        return self.connected and self.transport.is_connected()

    def _check_identity(self) -> None:
        env = self.transport.environment()
        if env != self.mode:
            raise IdentityMismatch(f"{self.venue} reports {env.value}, this adapter is configured for {self.mode.value}")
        accts = self.transport.accounts()
        if self.account_id not in accts:
            raise IdentityMismatch(f"{self.venue}: account {self.account_id} is not among {accts}")

    def _snapshot(self) -> None:
        """Fresh view of the venue: orders, positions, account. Until it completes every read is stale."""
        self._stale = True
        for vo in self._guard(self.transport.orders):
            self._remember(vo)
        self._positions = self._map_positions(self._guard(self.transport.positions))
        self._account = self._to_snapshot(self._guard(self.transport.account))
        self._stale = False

    def resync(self) -> None:
        if not self.is_connected():
            raise StaleSnapshot(f"{self.venue}: not connected")
        self._snapshot()

    def _fresh(self) -> None:
        if self._stale or not self.is_connected():
            raise StaleSnapshot(f"{self.venue}: snapshot not trustworthy: reconnect and resnapshot first")
        if getattr(self.transport, "needs_resync", False):  # e.g. IB 1102: connectivity restored
            self.transport.needs_resync = False
            self._snapshot()

    def capabilities(self) -> frozenset[Capability]:
        caps = set(self.transport.capabilities())
        if not self.allow_short:
            caps.discard(Capability.SHORT)
        caps.discard(Capability.FRACTIONAL)  # whole shares only: the backtest trades whole shares
        return frozenset(caps)

    def assert_mode(self, expected: Mode, account_id: str | None = None) -> None:
        if self.mode != Mode(expected):
            raise IdentityMismatch(f"{self.venue} adapter is {self.mode.value}, expected {Mode(expected).value}")
        if account_id is not None and account_id != self.account_id:
            raise IdentityMismatch(f"{self.venue}: account {self.account_id} != expected {account_id}")

    # ------------------------------------------------------------------------------------------- book
    def _map_positions(self, rows: list[VenuePosition]) -> dict[str, int]:
        by_id = self.map.by_venue_id
        out, unmapped = {}, []
        for p in rows:
            if p.qty == 0:
                continue
            if p.currency != "USD":
                raise CurrencyError(f"{self.venue}: position {p.symbol_hint or p.venue_id} in {p.currency} (USD only)")
            inst = by_id.get(str(p.venue_id))
            if inst is None and p.symbol_hint:  # qualify through the venue, then require the ids to agree
                try:
                    inst = self.map.resolve(p.symbol_hint, self.transport)
                except BrokerRejected:
                    inst = None
                if inst is not None and inst.venue_id != str(p.venue_id):
                    inst = None
            if inst is None:
                unmapped.append(f"{p.symbol_hint or '?'}({p.venue_id}) qty {p.qty}")
                continue
            out[inst.symbol] = out.get(inst.symbol, 0) + int(p.qty)
        if unmapped:
            raise UnmappedPosition(f"{self.venue}: positions we do not map (reconciliation break): {unmapped}")
        return out

    def _to_snapshot(self, a: VenueAccount) -> AccountSnapshot:
        """AC-20.1.10 / AC-20.1.11: express the account in USD with the venue's own rate; refuse third currencies."""
        if a.currency == "USD":
            rate = 1.0
        elif a.usd_per_unit and math.isfinite(a.usd_per_unit) and a.usd_per_unit > 0:
            rate = float(a.usd_per_unit)
        else:
            raise CurrencyError(f"{self.venue}: account in {a.currency} and no USD rate from the venue: halt")
        third = {c: v for c, v in a.cash_by_currency.items() if c not in ("USD", a.currency) and abs(v) > 0.005}
        if third:
            raise CurrencyError(f"{self.venue}: cash in a third currency {third} (reconciliation break)")
        return AccountSnapshot(a.account_id, self.mode, a.cash * rate, a.nav * rate, a.buying_power * rate,
                               self.clock().isoformat())

    def positions(self) -> dict[str, int]:
        self._fresh()
        self._positions = self._map_positions(self._guard(self.transport.positions))
        return dict(self._positions)

    def account(self) -> AccountSnapshot:
        self._fresh()
        self._account = self._to_snapshot(self._guard(self.transport.account))
        return self._account

    def cash(self) -> float:
        return self.account().cash

    def nav(self) -> float:
        return self.account().nav

    # ------------------------------------------------------------------------------------------- orders
    def _remember(self, vo: VenueOrder) -> BrokerOrder | None:
        if not vo.client_id:
            return None  # an order we did not place (manual): visible to reconciliation through positions
        inst = self.map.by_venue_id.get(str(vo.venue_id))
        state = vo.state
        if vo.tif == "OPG" and state == "CANCELED" and vo.client_id not in self._cancel_requested:
            state = "EXPIRED"  # an unfilled market-on-open remainder does not survive the open
        rec = BrokerOrder(vo.client_id, inst.symbol if inst else str(vo.venue_id), vo.signed_qty, 0.0, state,
                          filled_qty=vo.filled_qty, avg_price=vo.avg_price, submitted_at=vo.submitted_at,
                          order_type=vo.kind, tif=vo.tif, broker_order_id=vo.venue_order_id, updated=vo.updated)
        prev = self._orders.get(vo.client_id)
        if prev is not None and prev.ref_price:
            rec.ref_price = prev.ref_price
        self._orders[vo.client_id] = rec
        self._venue_to_client[vo.venue_order_id] = vo.client_id
        return rec

    def _kind(self, order: Order) -> str:
        ot = order.order_type
        if ot == "LMT" or ot == "MOC":
            return ot
        now = self.clock()
        if ot == "MKT" and in_regular_hours(now):
            return "MKT"
        if ot in ("MKT", "MOO"):  # placed outside regular hours: executes at the open
            if self.open_style == "moo":
                return "MOO"
            if in_regular_hours(now):
                return "MKT"  # after_open: the scheduled job sends market orders once the session is open
            raise BrokerRejected(f"{self.venue}: open_style after_open sends market orders only during regular "
                                 f"hours; it is {ny_now(now):%H:%M} ET (schedule the after-open job)")
        raise UnsupportedCapability(f"order type {ot!r} is not mapped")

    def submit(self, order: Order) -> BrokerOrder:
        if order.client_order_id in self._orders:  # idempotent: never a second order
            return self._orders[order.client_order_id]
        self._fresh()
        if not isinstance(order.qty, int) or isinstance(order.qty, bool) or order.qty < 1:
            raise BrokerRejected(f"quantity {order.qty!r}: whole shares >= 1 only (AC-20.1.5)")
        kind = self._kind(order)
        if KIND_CAPABILITY[kind] not in self.capabilities():
            raise UnsupportedCapability(f"{kind} is not supported by {self.venue}")
        if self.max_order_notional is not None and order.notional > self.max_order_notional:
            raise BrokerRejected(f"notional {order.notional:,.0f} exceeds the pilot cap {self.max_order_notional:,.0f}")
        inst = self.map.resolve(order.symbol, self.transport)
        if order.side == Side.SELL and order.qty > max(self._positions.get(order.symbol, 0), 0):
            if Capability.SHORT not in self.capabilities():
                raise UnsupportedCapability(f"{order.symbol}: selling {order.qty} would open a short (shorts disabled)")
            if inst.shortable is not True:
                raise BrokerRejected(f"{order.symbol}: borrow availability unknown or hard to borrow")
        found = self._guard(self.transport.find_order, order.client_order_id)  # restart-safe idempotency
        if found is not None:
            return self._remember(found)
        limit = None
        if kind == "LMT":
            px = order.limit_price if order.limit_price is not None else order.ref_price  # unpriced LMT: at ref
            limit = round_to_tick(float(px), inst.min_tick)
        spec = OrderSpec(order.client_order_id, inst, order.side, int(order.qty), kind, limit, float(order.ref_price))
        vo = self._guard(self.transport.place, spec)
        rec = self._remember(vo)
        rec.ref_price = float(order.ref_price)
        rec.symbol = order.symbol
        return rec

    def get_order(self, client_order_id: str) -> BrokerOrder | None:
        if self.is_connected():
            vo = self._guard(self.transport.find_order, client_order_id)
            if vo is not None:
                return self._remember(vo)
        return self._orders.get(client_order_id)

    def open_orders(self) -> list[BrokerOrder]:
        self._fresh()
        for vo in self._guard(self.transport.orders):
            self._remember(vo)
        return [r for r in self._orders.values() if r.state in OPEN_STATES]

    def cancel(self, client_order_id: str) -> bool:
        """True only when the venue confirms the cancel (AC-20.1.9). There is no modify."""
        self._fresh()
        vo = self._guard(self.transport.find_order, client_order_id)
        if vo is None or vo.state in CLOSED_STATES:
            return False
        self._cancel_requested.add(client_order_id)
        ok = bool(self._guard(self.transport.cancel, vo))
        after = self._guard(self.transport.find_order, client_order_id)
        if after is not None:
            self._remember(after)
        return ok and after is not None and after.state == "CANCELED"

    # ------------------------------------------------------------------------------------------- fills
    def fills(self, since: str | None = None) -> list[Fill]:
        """Re-read from the venue (fills while disconnected are found); a correction replaces its original."""
        rows = self._guard(self.transport.fills, since)
        latest: dict[str, VenueFill] = {}
        for f in rows:
            if f.group not in latest or f.revision > latest[f.group].revision:
                latest[f.group] = f
        by_id = self.map.by_venue_id
        out = []
        for f in sorted(latest.values(), key=lambda x: (x.time, x.group)):
            coid = f.client_id or self._venue_to_client.get(f.venue_order_id, "")
            inst = by_id.get(str(f.venue_id))
            out.append(Fill(coid, inst.symbol if inst else str(f.venue_id), int(f.qty), float(f.price),
                            float(f.commission), f.time, currency=f.currency,
                            commission_currency=f.commission_currency,
                            venue=f"{self.venue}:derived" if f.derived else self.venue))
        return [f for f in out if since is None or f.time > since]
