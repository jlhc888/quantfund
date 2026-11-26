"""Reconciliation and trade journal (SPEC-06 §06.7; Bernut ch10, ML4T ch25).

* ``reconcile``: internal vs broker positions. Any break -> caller HALTS (auto-correction turns record
  errors into trading errors).
* ``classify``: Wald's principle — log missed trades (signal, no fill) and overrides (fill, no signal).
* ``FifoLedger``: FIFO lots with partial closes and reversals, realised P&L, MAE/MFE.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd


def reconcile(internal: dict[str, float], broker: dict[str, float], tol: float = 0.0) -> list[dict]:
    breaks = []
    for s in sorted(set(internal) | set(broker)):
        a, b = internal.get(s, 0), broker.get(s, 0)
        if abs(a - b) > tol:
            breaks.append({"symbol": s, "internal": a, "broker": b, "diff": b - a})
    return breaks


def classify(orders: pd.DataFrame, fills: pd.DataFrame, key: str = "client_order_id") -> pd.DataFrame:
    m = orders.merge(fills, on=key, how="outer", indicator=True, suffixes=("_order", "_fill"))
    m["status"] = m["_merge"].map({"both": "matched", "left_only": "missed", "right_only": "override"})
    return m.drop(columns="_merge")


@dataclass
class Lot:
    qty: float  # signed
    price: float
    date: object


@dataclass
class ClosedTrade:
    symbol: str
    qty: float  # signed qty of the closed lot (+ long, - short)
    entry_price: float
    exit_price: float
    entry_date: object
    exit_date: object

    @property
    def pnl(self) -> float:
        return self.qty * (self.exit_price - self.entry_price)


class FifoLedger:
    def __init__(self):
        self.lots: dict[str, deque[Lot]] = {}
        self.closed: list[ClosedTrade] = []

    def position(self, symbol: str) -> float:
        return sum(l.qty for l in self.lots.get(symbol, ()))

    def trade(self, symbol: str, qty: float, price: float, date=None) -> float:
        """Apply a signed trade. Returns realised P&L from closed lots."""
        lots = self.lots.setdefault(symbol, deque())
        realised = 0.0
        remaining = qty
        while remaining != 0 and lots and np.sign(lots[0].qty) == -np.sign(remaining):
            lot = lots[0]
            close_qty = -np.sign(remaining) * min(abs(remaining), abs(lot.qty))  # signed in lot direction
            ct = ClosedTrade(symbol, close_qty, lot.price, price, lot.date, date)
            self.closed.append(ct)
            realised += ct.pnl
            lot.qty -= close_qty
            remaining += close_qty
            if lot.qty == 0:
                lots.popleft()
        if remaining != 0:  # open new lot / add / reversal surplus
            lots.append(Lot(remaining, price, date))
        return realised

    @property
    def realised_pnl(self) -> float:
        return sum(t.pnl for t in self.closed)


def mae_mfe(trade: ClosedTrade, closes: pd.Series) -> tuple[float, float]:
    """Max adverse / favourable excursion over the holding period, as fraction of entry (Bernut ch10)."""
    path = closes.loc[trade.entry_date : trade.exit_date]
    if path.empty:
        return 0.0, 0.0
    rel = (path / trade.entry_price - 1) * np.sign(trade.qty)
    return float(-min(rel.min(), 0)), float(max(rel.max(), 0))
