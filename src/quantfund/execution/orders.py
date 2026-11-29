"""Orders and targets -> orders (SPEC-06 §06.4; Cookbook ch14 order_target_percent, ML4T ch25 idempotency)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

import numpy as np
import pandas as pd


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    client_order_id: str
    symbol: str
    side: Side
    qty: int
    order_type: str = "MKT"
    limit_price: float | None = None
    strategy: str = ""
    decision_date: str = ""
    ref_price: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def signed_qty(self) -> int:
        return self.qty if self.side == Side.BUY else -self.qty

    @property
    def notional(self) -> float:
        return abs(self.qty * self.ref_price)


@dataclass(frozen=True)
class Fill:
    client_order_id: str
    symbol: str
    qty: int  # signed
    price: float
    commission: float
    time: str
    # SPEC-20 §20.1: additive, defaulted fields, so paper/shadow fills and old journals still load
    currency: str = "USD"
    commission_currency: str = "USD"
    venue: str = ""


def client_order_id(strategy: str, symbol: str, decision_date: str, version: str = "v1") -> str:
    """Deterministic id: retries of the same decision are idempotent at the broker."""
    return hashlib.sha1(f"{strategy}|{symbol}|{decision_date}|{version}".encode()).hexdigest()[:20]


def targets_to_orders(
    target_weights: pd.Series,
    positions: dict[str, int],
    prices: pd.Series,
    nav: float,
    strategy: str,
    decision_date: str,
    version: str = "v1",
    lot: int = 1,
    min_trade_notional: float = 100.0,
) -> list[Order]:
    syms = sorted(set(target_weights.index) | {s for s, q in positions.items() if q != 0})
    orders = []
    for s in syms:
        px = float(prices.get(s, np.nan))
        if not np.isfinite(px) or px <= 0:
            continue
        w = float(target_weights.get(s, 0.0) if np.isfinite(target_weights.get(s, 0.0)) else 0.0)
        desired = int(np.trunc(w * nav / px / lot) * lot)  # round toward zero (conservative)
        delta = desired - int(positions.get(s, 0))
        if delta == 0 or abs(delta) * px < min_trade_notional:
            continue
        orders.append(Order(client_order_id(strategy, s, decision_date, version), s,
                            Side.BUY if delta > 0 else Side.SELL, abs(delta), strategy=strategy,
                            decision_date=decision_date, ref_price=px))
    # sells first so they release cash for buys (Hands-On ch8 call_seq)
    return sorted(orders, key=lambda o: (o.side != Side.SELL, o.symbol))
