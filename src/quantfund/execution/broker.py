"""Broker protocol v2 and venues (SPEC-08 §08.2).

The protocol answers the questions recovery and reconciliation need: is this the right account (mode), did
order X reach the venue (``get_order`` by OUR id), what filled since T (``fills``), is the snapshot fresh
(``StaleSnapshot`` after a disconnect), can the venue do this (``capabilities``).

Venues
  * ``PaperBroker``  — paper account. ``fill_mode="next_open"`` (default): post-close orders are market-on-open
    with TIF=OPG; ``settle(open_prices)`` fills them at the next open, capped by participation, and any unfilled
    remainder EXPIRES at the open (as on a real exchange). ``fill_mode="immediate"`` fills at the mark on submit.
  * ``ShadowBroker`` — identical fill model, virtual book (promotion evidence must use the backtest's model).
  * ``FaultyVenue``  — drill wrapper injecting rejects, timeouts (before/after accept), disconnects, bad echoes.

Extension point — Interactive Brokers (Cookbook ch12-14, ML4T ch25): implement this protocol over ``ib_async``
against IB Gateway (ports 4001 live / 4002 paper), one clientId per process, ``orderRef`` = client_order_id,
heartbeat via ``reqCurrentTime``, reconnect with backoff, and reconcile before resuming. Every adapter must pass
``execution.contract.broker_contract_checks`` before it may trade.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import numpy as np

from quantfund.core.persist import AtomicJSON
from quantfund.costs.models import CostModel
from quantfund.execution.orders import Fill, Order


class Mode(StrEnum):
    SHADOW = "shadow"
    PAPER = "paper"
    LIVE = "live"


class Capability(StrEnum):
    MARKET = "market"
    LIMIT = "limit"
    MOO = "moo"
    MOC = "moc"
    SHORT = "short"
    FRACTIONAL = "fractional"


ORDER_TYPE_CAPABILITY = {"MKT": Capability.MARKET, "MOO": Capability.MOO, "LMT": Capability.LIMIT, "MOC": Capability.MOC}
OPEN_STATES = ("SUBMITTED", "PARTIALLY_FILLED")
CLOSED_STATES = ("FILLED", "CANCELED", "EXPIRED", "REJECTED")


class BrokerError(RuntimeError):
    pass


class BrokerRejected(BrokerError):
    """Venue refused the order; no side effect."""


class SubmitTimeout(BrokerError):
    """Outcome unknown: the order may or may not have reached the venue (resolve via get_order)."""


class BrokerDisconnected(BrokerError):
    pass


class StaleSnapshot(BrokerError):
    """Positions/account cannot be trusted until a reconnect and a fresh snapshot."""


class IdentityMismatch(BrokerError):
    """Wrong account or mode (e.g. a PAPER approval against a LIVE account)."""


class UnsupportedCapability(BrokerError):
    pass


class BrokerContractError(BrokerError):
    """The venue's answer does not echo the request (wrong coid/symbol/qty): trust is gone."""


@dataclass(frozen=True)
class AccountSnapshot:
    account_id: str
    mode: Mode
    cash: float
    nav: float
    buying_power: float
    as_of: str


@dataclass
class BrokerOrder:
    """The broker's view of one order."""

    client_order_id: str
    symbol: str
    signed_qty: int
    ref_price: float
    state: str  # SUBMITTED | PARTIALLY_FILLED | FILLED | CANCELED | EXPIRED | REJECTED
    filled_qty: int = 0
    avg_price: float | None = None
    submitted_at: str = ""
    order_type: str = "MOO"
    tif: str = "OPG"
    broker_order_id: str = ""
    updated: str = ""

    @property
    def remaining_signed_qty(self) -> int:
        return self.signed_qty - self.filled_qty if self.state in OPEN_STATES else 0


BrokerOrderRecord = BrokerOrder  # backwards-compatible name


class Broker(Protocol):
    mode: Mode

    def connect(self) -> None: ...
    def disconnect(self) -> None: ...
    def is_connected(self) -> bool: ...
    def capabilities(self) -> frozenset[Capability]: ...
    def assert_mode(self, expected: Mode, account_id: str | None = None) -> None: ...
    def account(self) -> AccountSnapshot: ...
    def positions(self) -> dict[str, int]: ...
    def cash(self) -> float: ...
    def open_orders(self) -> list[BrokerOrder]: ...
    def get_order(self, client_order_id: str) -> BrokerOrder | None: ...
    def submit(self, order: Order) -> BrokerOrder: ...
    def cancel(self, client_order_id: str) -> bool: ...
    def fills(self, since: str | None = None) -> list[Fill]: ...


def checked_submit(broker: Broker, order: Order) -> BrokerOrder:
    """Submit and verify the venue's answer echoes the request (SPEC-08 §08.2 contract check)."""
    res = broker.submit(order)
    if (res is None or res.client_order_id != order.client_order_id or res.symbol != order.symbol
            or int(res.signed_qty) != int(order.signed_qty)):
        raise BrokerContractError(f"venue answer does not echo request {order.client_order_id}: {res!r}")
    return res


class PaperBroker:
    """Paper venue; idempotent on client_order_id; state persisted atomically (SPEC-08 §08.1)."""

    mode = Mode.PAPER

    def __init__(self, cash: float = 1_000_000.0, cost_model: CostModel | None = None,
                 state_path: str | Path | None = None, adv_notional: float = 5e7, sigma_daily: float = 0.02,
                 fill_mode: str = "next_open", account_id: str = "PAPER-1"):
        self.cost_model = cost_model or CostModel()
        self.store = AtomicJSON(state_path) if state_path else None
        self.adv, self.sigma, self.fill_mode, self.account_id = adv_notional, sigma_daily, fill_mode, account_id
        self._cash: float = cash
        self._pos: dict[str, int] = {}
        self._fills: list[Fill] = []
        self._orders: dict[str, BrokerOrder] = {}
        self.connected, self._stale = True, False
        if self.store and (loaded := self.store.load()):
            st = loaded[0]
            self._cash, self._pos = st["cash"], st["positions"]
            self._fills = [Fill(**f) for f in st["fills"]]
            self._orders = {k: BrokerOrder(**v) for k, v in st["orders"].items()}
        self.mark_prices: dict[str, float] = {}

    # ---- persistence
    def _save(self) -> None:
        if self.store:
            self.store.save({"cash": self._cash, "positions": self._pos,
                             "fills": [asdict(f) for f in self._fills],
                             "orders": {k: asdict(v) for k, v in self._orders.items()}})

    # ---- session / identity
    def connect(self) -> None:
        self.connected, self._stale = True, False

    def disconnect(self) -> None:
        self.connected, self._stale = False, True

    def is_connected(self) -> bool:
        return self.connected

    def capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.MARKET, Capability.MOO, Capability.SHORT})

    def assert_mode(self, expected: Mode, account_id: str | None = None) -> None:
        if self.mode != Mode(expected):
            raise IdentityMismatch(f"venue is {self.mode.value}, expected {Mode(expected).value}")
        if account_id is not None and account_id != self.account_id:
            raise IdentityMismatch(f"account {self.account_id} != expected {account_id}")

    def _fresh(self) -> None:
        if self._stale or not self.connected:
            raise StaleSnapshot("snapshot not trustworthy: reconnect and resnapshot first")

    # ---- book
    def set_prices(self, prices: dict[str, float]) -> None:
        self.mark_prices.update({k: float(v) for k, v in prices.items() if np.isfinite(v)})

    def positions(self) -> dict[str, int]:
        self._fresh()
        return {k: v for k, v in self._pos.items() if v != 0}

    def cash(self) -> float:
        return self._cash

    def nav(self) -> float:
        return self._cash + sum(q * self.mark_prices.get(s, 0.0) for s, q in self._pos.items())

    def account(self) -> AccountSnapshot:
        self._fresh()
        nav = self.nav()
        return AccountSnapshot(self.account_id, self.mode, self._cash, nav, 2 * nav, datetime.now(UTC).isoformat())

    # ---- orders
    def _fill(self, rec: BrokerOrder, qty: int, px: float, ts: str, adv: float, sigma: float) -> None:
        commission = float(self.cost_model.cost(abs(qty) * px, adv, sigma))
        self._cash -= qty * px + commission
        self._pos[rec.symbol] = self._pos.get(rec.symbol, 0) + qty
        self._fills.append(Fill(rec.client_order_id, rec.symbol, qty, px, commission, ts))
        prev = rec.filled_qty
        rec.filled_qty += qty
        rec.avg_price = px if not prev else (rec.avg_price * prev + px * qty) / rec.filled_qty
        rec.state = "FILLED" if rec.filled_qty == rec.signed_qty else "PARTIALLY_FILLED"
        rec.updated = ts

    def submit(self, order: Order) -> BrokerOrder:
        if order.client_order_id in self._orders:
            return self._orders[order.client_order_id]  # idempotent: never a second order
        otype = order.order_type if order.order_type in ORDER_TYPE_CAPABILITY else "MKT"
        if self.fill_mode == "next_open" and otype == "MKT":
            otype = "MOO"  # a post-close market order is a market-on-open order
        if ORDER_TYPE_CAPABILITY[otype] not in self.capabilities():
            raise UnsupportedCapability(f"{otype} not supported by {type(self).__name__}")
        now = datetime.now(UTC).isoformat()
        rec = BrokerOrder(order.client_order_id, order.symbol, order.signed_qty, order.ref_price, "SUBMITTED",
                          submitted_at=now, order_type=otype, tif="OPG" if otype == "MOO" else "DAY",
                          broker_order_id=f"P{len(self._orders) + 1:08d}", updated=now)
        self._orders[rec.client_order_id] = rec
        if self.fill_mode == "immediate":
            self._fill(rec, rec.signed_qty, self.mark_prices.get(order.symbol, order.ref_price), now, self.adv, self.sigma)
        self._save()
        return rec

    def apply_corporate_actions(self, ratios: dict[str, float]) -> None:
        """Split/consolidation ratio r: positions and working orders scale by r (as real brokers do)."""
        for s, r in ratios.items():
            if not np.isfinite(r) or r == 1:
                continue
            if s in self._pos:
                self._pos[s] = round(self._pos[s] * r)
            for rec in self._orders.values():
                if rec.symbol == s and rec.state in OPEN_STATES:
                    rec.signed_qty = round(rec.signed_qty * r)
                    rec.filled_qty = round(rec.filled_qty * r)
        self._save()

    def settle(self, open_prices: dict[str, float], ts: str | None = None, adv_shares: dict[str, float] | None = None,
               max_participation: float | None = None, adv_notional: dict[str, float] | None = None,
               sigma: dict[str, float] | None = None) -> list[Fill]:
        """Fill working orders at the session open. Per symbol, total fills are capped at
        ``max_participation × adv_shares`` (trailing ADV known at the decision). OPG remainders expire."""
        ts = ts or datetime.now(UTC).isoformat()
        out, used = [], {}
        for rec in list(self._orders.values()):
            if rec.state not in OPEN_STATES:
                continue
            px = open_prices.get(rec.symbol)
            remaining = rec.signed_qty - rec.filled_qty
            if px is not None and np.isfinite(px):
                q = remaining
                if max_participation is not None and adv_shares is not None:
                    budget = max_participation * float(np.nan_to_num(adv_shares.get(rec.symbol, 0.0)))
                    left = max(budget - used.get(rec.symbol, 0.0), 0.0)
                    q = int(np.sign(remaining) * min(abs(remaining), np.trunc(left)))
                if q != 0:
                    a = float(np.nan_to_num((adv_notional or {}).get(rec.symbol, self.adv), nan=1e6))
                    sg = float(np.nan_to_num((sigma or {}).get(rec.symbol, self.sigma), nan=0.02))
                    self._fill(rec, q, float(px), ts, a, sg)
                    used[rec.symbol] = used.get(rec.symbol, 0.0) + abs(q)
                    out.append(self._fills[-1])
            if rec.tif == "OPG" and rec.state in OPEN_STATES:
                rec.state, rec.updated = "EXPIRED", ts  # market-on-open remainder does not survive the open
        self._save()
        return out

    def cancel(self, client_order_id: str) -> bool:
        rec = self._orders.get(client_order_id)
        if rec and rec.state in OPEN_STATES:
            rec.state = "CANCELED"
            self._save()
            return True
        return False

    def open_orders(self) -> list[BrokerOrder]:
        self._fresh()
        return [r for r in self._orders.values() if r.state in OPEN_STATES]

    def get_order(self, client_order_id: str) -> BrokerOrder | None:
        return self._orders.get(client_order_id)

    def fills(self, since: str | None = None) -> list[Fill]:
        return [f for f in self._fills if since is None or f.time > since]


class ShadowBroker(PaperBroker):
    """Virtual book driven by real data, with exactly the backtest's fill model (next open, costs, cap)."""

    mode = Mode.SHADOW

    def __init__(self, *a, **k):
        k.setdefault("account_id", "SHADOW-1")
        k["fill_mode"] = "next_open"
        super().__init__(*a, **k)


@dataclass
class FaultyVenue:
    """Wraps a venue and injects faults by submit-call index (1-based) — for tests and qualification drills.

    faults: {n: "reject" | "timeout_before_accept" | "timeout_after_accept" | "disconnect" | "bad_echo"}
    """

    inner: PaperBroker
    faults: dict[int, str] = field(default_factory=dict)
    calls: int = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @property
    def mode(self) -> Mode:
        return self.inner.mode

    def submit(self, order: Order) -> BrokerOrder:
        self.calls += 1
        fault = self.faults.get(self.calls)
        if fault == "reject":
            raise BrokerRejected(f"venue rejected {order.client_order_id}")
        if fault == "timeout_before_accept":
            raise SubmitTimeout("timeout; the request never reached the venue")
        if fault == "disconnect":
            self.inner.disconnect()
            raise BrokerDisconnected("connection lost during submit")
        res = self.inner.submit(order)
        if fault == "timeout_after_accept":
            raise SubmitTimeout("timeout after the venue accepted the order")
        if fault == "bad_echo":
            return BrokerOrder(res.client_order_id, res.symbol, res.signed_qty + 1, res.ref_price, res.state)
        return res
