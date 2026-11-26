"""Broker protocol and a paper broker (SPEC-06 §06.6).

Extension point — Interactive Brokers (Cookbook ch12-14, ML4T ch25): implement ``Broker`` over ``ib_async``
against IB Gateway (ports 4001 live / 4002 paper), one clientId per process, ``nextValidId`` for order ids,
heartbeat via ``reqCurrentTime``, reconnect with exponential backoff and — before resuming — reconcile
open orders, executions, positions and account values. Persist ``client_order_id`` before submitting.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from quantfund.costs.models import CostModel
from quantfund.execution.orders import Fill, Order


class Broker(Protocol):
    def positions(self) -> dict[str, int]: ...
    def cash(self) -> float: ...
    def submit(self, order: Order) -> str: ...
    def cancel(self, client_order_id: str) -> None: ...
    def open_orders(self) -> list[Order]: ...
    def fills(self) -> list[Fill]: ...
    def is_connected(self) -> bool: ...


class PaperBroker:
    """Fills market orders immediately at a supplied price with costs; idempotent on client_order_id.

    State persists to ``state_path`` so restarts and reconciliation behave like a real broker.
    """

    def __init__(self, cash: float = 1_000_000.0, cost_model: CostModel | None = None,
                 state_path: str | Path | None = None, adv_notional: float = 5e7, sigma_daily: float = 0.02):
        self.cost_model = cost_model or CostModel()
        self.state_path = Path(state_path) if state_path else None
        self.adv, self.sigma = adv_notional, sigma_daily
        self._cash, self._pos, self._fills, self._seen = cash, {}, [], set()
        self.connected = True
        if self.state_path and self.state_path.exists():
            s = json.loads(self.state_path.read_text())
            self._cash, self._pos, self._seen = s["cash"], s["positions"], set(s["seen"])
            self._fills = [Fill(**f) for f in s["fills"]]
        self.mark_prices: dict[str, float] = {}

    def _save(self):
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps({"cash": self._cash, "positions": self._pos,
                                                   "seen": sorted(self._seen),
                                                   "fills": [f.__dict__ for f in self._fills]}))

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

    def submit(self, order: Order) -> str:
        if order.client_order_id in self._seen:
            return order.client_order_id  # idempotent retry
        px = self.mark_prices.get(order.symbol, order.ref_price)
        notional = order.qty * px
        commission = float(self.cost_model.cost(notional, self.adv, self.sigma))
        q = order.signed_qty
        self._cash -= q * px + commission
        self._pos[order.symbol] = self._pos.get(order.symbol, 0) + q
        self._fills.append(Fill(order.client_order_id, order.symbol, q, px, commission,
                                datetime.now(UTC).isoformat()))
        self._seen.add(order.client_order_id)
        self._save()
        return order.client_order_id

    def cancel(self, client_order_id: str) -> None:
        return None  # paper fills are immediate

    def open_orders(self) -> list[Order]:
        return []

    def fills(self) -> list[Fill]:
        return list(self._fills)
