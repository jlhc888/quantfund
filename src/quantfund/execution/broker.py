"""Broker protocol and a paper broker (SPEC-06 §06.6).

Extension point — Interactive Brokers (Cookbook ch12-14, ML4T ch25): implement ``Broker`` over ``ib_async``
against IB Gateway (ports 4001 live / 4002 paper), one clientId per process, ``nextValidId`` for order ids,
heartbeat via ``reqCurrentTime``, reconnect with exponential backoff and — before resuming — reconcile
open orders, executions, positions and account values. Persist ``client_order_id`` before submitting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from quantfund.core.persist import AtomicJSON
from quantfund.costs.models import CostModel
from quantfund.execution.orders import Fill, Order


@dataclass
class BrokerOrderRecord:
    """The broker's view of one order (subset of SPEC-08 §08.2 BrokerOrder)."""

    client_order_id: str
    symbol: str
    signed_qty: int
    ref_price: float
    state: str  # SUBMITTED | FILLED | CANCELED
    filled_qty: int = 0
    avg_price: float | None = None
    submitted_at: str = ""

    @property
    def remaining_signed_qty(self) -> int:
        return self.signed_qty - self.filled_qty


class Broker(Protocol):
    def positions(self) -> dict[str, int]: ...
    def cash(self) -> float: ...
    def submit(self, order: Order) -> str: ...
    def cancel(self, client_order_id: str) -> None: ...
    def open_orders(self) -> list[BrokerOrderRecord]: ...
    def get_order(self, client_order_id: str) -> BrokerOrderRecord | None: ...
    def fills(self, since: str | None = None) -> list[Fill]: ...
    def is_connected(self) -> bool: ...


class PaperBroker:
    """Paper venue; idempotent on client_order_id; state persisted atomically (SPEC-08 §08.1).

    ``fill_mode="next_open"`` (the realistic default for a post-close daily runner) leaves orders working
    until ``settle(open_prices)`` is called at the next session open, exactly like a real broker's
    market-on-open fills. ``fill_mode="immediate"`` fills at the current mark on submit.
    """

    def __init__(self, cash: float = 1_000_000.0, cost_model: CostModel | None = None,
                 state_path: str | Path | None = None, adv_notional: float = 5e7, sigma_daily: float = 0.02,
                 fill_mode: str = "next_open"):
        self.cost_model = cost_model or CostModel()
        self.store = AtomicJSON(state_path) if state_path else None
        self.adv, self.sigma, self.fill_mode = adv_notional, sigma_daily, fill_mode
        self._cash: float = cash
        self._pos: dict[str, int] = {}
        self._fills: list[Fill] = []
        self._orders: dict[str, BrokerOrderRecord] = {}
        self.connected = True
        if self.store and (loaded := self.store.load()):
            st = loaded[0]
            self._cash, self._pos = st["cash"], st["positions"]
            self._fills = [Fill(**f) for f in st["fills"]]
            self._orders = {k: BrokerOrderRecord(**v) for k, v in st["orders"].items()}
        self.mark_prices: dict[str, float] = {}

    def _save(self) -> None:
        if self.store:
            self.store.save({"cash": self._cash, "positions": self._pos,
                             "fills": [asdict(f) for f in self._fills],
                             "orders": {k: asdict(v) for k, v in self._orders.items()}})

    def set_prices(self, prices: dict[str, float]) -> None:
        self.mark_prices.update({k: float(v) for k, v in prices.items() if np.isfinite(v)})

    def positions(self) -> dict[str, int]:
        return {k: v for k, v in self._pos.items() if v != 0}

    def cash(self) -> float:
        return self._cash

    def nav(self) -> float:
        return self._cash + sum(q * self.mark_prices.get(s, 0.0) for s, q in self._pos.items())

    def is_connected(self) -> bool:
        return self.connected

    def _fill(self, rec: BrokerOrderRecord, px: float, ts: str) -> None:
        q = rec.remaining_signed_qty
        commission = float(self.cost_model.cost(abs(q) * px, self.adv, self.sigma))
        self._cash -= q * px + commission
        self._pos[rec.symbol] = self._pos.get(rec.symbol, 0) + q
        self._fills.append(Fill(rec.client_order_id, rec.symbol, q, px, commission, ts))
        rec.filled_qty += q
        rec.avg_price, rec.state = px, "FILLED"

    def submit(self, order: Order) -> str:
        if order.client_order_id in self._orders:
            return order.client_order_id  # idempotent retry: never a second order
        now = datetime.now(UTC).isoformat()
        rec = BrokerOrderRecord(order.client_order_id, order.symbol, order.signed_qty, order.ref_price,
                                "SUBMITTED", submitted_at=now)
        self._orders[rec.client_order_id] = rec
        if self.fill_mode == "immediate":
            self._fill(rec, self.mark_prices.get(order.symbol, order.ref_price), now)
        self._save()
        return order.client_order_id

    def settle(self, open_prices: dict[str, float], ts: str | None = None) -> list[Fill]:
        """Fill every working order at the session open (market-on-open)."""
        ts = ts or datetime.now(UTC).isoformat()
        out = []
        for rec in self._orders.values():
            px = open_prices.get(rec.symbol)
            if rec.state == "SUBMITTED" and px is not None and np.isfinite(px):
                self._fill(rec, float(px), ts)
                out.append(self._fills[-1])
        self._save()
        return out

    def cancel(self, client_order_id: str) -> None:
        rec = self._orders.get(client_order_id)
        if rec and rec.state == "SUBMITTED":
            rec.state = "CANCELED"
            self._save()

    def open_orders(self) -> list[BrokerOrderRecord]:
        return [r for r in self._orders.values() if r.state == "SUBMITTED"]

    def get_order(self, client_order_id: str) -> BrokerOrderRecord | None:
        return self._orders.get(client_order_id)

    def fills(self, since: str | None = None) -> list[Fill]:
        return [f for f in self._fills if since is None or f.time > since]
