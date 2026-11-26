"""Order state machine (SPEC-06 §06.3; HFT ch2 OMS, ML4T ch25).

Handles out-of-order messages (fill before ack implies ack) and the cancel/fill race (PENDING_CANCEL ->
FILLED is legal and logged). Illegal transitions raise instead of being silently absorbed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from quantfund.execution.orders import Order


class OrderState(str, Enum):
    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    PENDING_CANCEL = "PENDING_CANCEL"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


S = OrderState
TERMINAL = {S.FILLED, S.CANCELED, S.REJECTED, S.EXPIRED}
TRANSITIONS: dict[OrderState, set[OrderState]] = {
    S.CREATED: {S.SUBMITTED, S.REJECTED},
    S.SUBMITTED: {S.ACKNOWLEDGED, S.REJECTED, S.PARTIALLY_FILLED, S.FILLED, S.PENDING_CANCEL},
    S.ACKNOWLEDGED: {S.PARTIALLY_FILLED, S.FILLED, S.PENDING_CANCEL, S.EXPIRED, S.CANCELED},
    S.PARTIALLY_FILLED: {S.PARTIALLY_FILLED, S.FILLED, S.PENDING_CANCEL, S.EXPIRED, S.CANCELED},
    S.PENDING_CANCEL: {S.CANCELED, S.FILLED, S.PARTIALLY_FILLED},
    S.FILLED: set(), S.CANCELED: set(), S.REJECTED: set(), S.EXPIRED: set(),
}


class InvalidTransition(RuntimeError):
    pass


@dataclass
class ManagedOrder:
    order: Order
    state: OrderState = S.CREATED
    filled_qty: int = 0
    avg_fill_price: float = 0.0
    history: list[tuple[str, str]] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return self.order.qty - self.filled_qty

    def _to(self, new: OrderState, note: str = "") -> None:
        if new not in TRANSITIONS[self.state]:
            raise InvalidTransition(f"{self.order.client_order_id}: {self.state} -> {new}")
        self.history.append((f"{self.state.value}->{new.value}", note))
        self.state = new

    def submit(self):
        self._to(S.SUBMITTED)

    def ack(self):
        self._to(S.ACKNOWLEDGED)

    def reject(self, reason: str):
        self._to(S.REJECTED, reason)

    def request_cancel(self):
        self._to(S.PENDING_CANCEL)

    def canceled(self):
        self._to(S.CANCELED)

    def expire(self):
        self._to(S.EXPIRED)

    def fill(self, qty: int, price: float) -> None:
        qty = abs(int(qty))
        if qty <= 0:
            raise ValueError("fill qty must be positive")
        if qty > self.remaining:
            raise InvalidTransition(f"overfill: {qty} > remaining {self.remaining}")
        target = S.FILLED if qty == self.remaining else S.PARTIALLY_FILLED
        if target not in TRANSITIONS[self.state]:  # validate BEFORE mutating any state
            raise InvalidTransition(f"{self.order.client_order_id}: {self.state} -> {target}")
        new_filled = self.filled_qty + qty
        self.avg_fill_price = (self.avg_fill_price * self.filled_qty + price * qty) / new_filled
        self.filled_qty = new_filled
        note = "race: fill after cancel request" if self.state == S.PENDING_CANCEL else ""
        self._to(S.FILLED if self.remaining == 0 else S.PARTIALLY_FILLED, note)


class OMS:
    def __init__(self):
        self.orders: dict[str, ManagedOrder] = {}

    def add(self, order: Order) -> ManagedOrder:
        if order.client_order_id in self.orders:
            raise ValueError(f"duplicate client_order_id {order.client_order_id}")
        mo = ManagedOrder(order)
        self.orders[order.client_order_id] = mo
        return mo

    def open_orders(self) -> list[ManagedOrder]:
        return [m for m in self.orders.values() if m.state not in TERMINAL]
