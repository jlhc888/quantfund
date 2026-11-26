"""Pre-trade risk checks (SPEC-06 §06.5; SEC 15c3-5 style; HFT ch2 "reject internally first").

The checks see the *post-trade* portfolio, so an order that would breach a limit never reaches the broker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantfund.execution.orders import Order
from quantfund.risk.killswitch import KillLevel
from quantfund.risk.limits import RiskLimits


@dataclass(frozen=True)
class CheckResult:
    order: Order
    accepted: bool
    reason: str = ""


def _reduces(order: Order, current: int) -> bool:
    return current != 0 and np.sign(order.signed_qty) == -np.sign(current) and abs(order.signed_qty) <= abs(current)


def check_orders(
    orders: list[Order],
    positions: dict[str, int],
    prices: pd.Series,
    nav: float,
    limits: RiskLimits,
    kill_level: KillLevel = KillLevel.CLEAR,
    price_age_days: pd.Series | None = None,
    seen_ids: set[str] | None = None,
    open_orders: list | tuple = (),
) -> list[CheckResult]:
    """Limits apply to the REACHABLE book (SPEC-08 §08.5): positions plus the remaining quantity of every
    working order. Working orders are reserved before the new basket is evaluated."""
    seen = set(seen_ids or ())
    pos = {k: int(v) for k, v in positions.items()}
    for wo in open_orders:  # reservation: remaining qty of working orders counts against every limit
        pos[wo.symbol] = pos.get(wo.symbol, 0) + int(wo.remaining_signed_qty)
        seen.add(wo.client_order_id)
    results: list[CheckResult] = []

    def weights_after(p: dict[str, int]) -> pd.Series:
        return pd.Series({s: q * float(prices.get(s, np.nan)) / nav for s, q in p.items()}, dtype=float).fillna(0)

    for o in orders:
        reason = ""
        cur = pos.get(o.symbol, 0)
        if o.client_order_id in seen:
            reason = "duplicate_client_order_id"
        elif kill_level >= KillLevel.SHUTDOWN or kill_level in (KillLevel.PAUSE_SIGNALS, KillLevel.CANCEL_ORDERS):
            reason = f"kill_switch_{kill_level.name}"
        elif kill_level == KillLevel.FLATTEN and not _reduces(o, cur):
            reason = "kill_switch_FLATTEN_non_reducing"
        elif o.symbol in limits.restricted:
            reason = "restricted_symbol"
        elif price_age_days is not None and price_age_days.get(o.symbol, 0) > limits.max_price_age_days:
            reason = "stale_price"
        elif o.notional > limits.max_order_notional_pct * nav:
            reason = "order_notional_cap"
        else:
            new_w = (cur + o.signed_qty) * float(prices.get(o.symbol, np.nan)) / nav
            if abs(new_w) > limits.max_weight + 1e-9 and not _reduces(o, cur):
                reason = "max_weight"
        if reason:
            results.append(CheckResult(o, False, reason))
        else:
            pos[o.symbol] = cur + o.signed_qty
            seen.add(o.client_order_id)
            results.append(CheckResult(o, True))

    # Portfolio-level limits are properties of the whole post-trade BASKET, not of each order in sequence:
    # a dollar-neutral basket starting flat would otherwise fail the net band on its first few legs.
    w = weights_after(pos)
    basket_reason = ""
    if w.abs().sum() > limits.max_gross + 1e-9:
        basket_reason = "basket_max_gross"
    elif not (limits.net_min - 1e-9 <= w.sum() <= limits.net_max + 1e-9):
        basket_reason = "basket_net_band"
    if basket_reason:  # fail safe: keep only orders that reduce existing risk
        cur0 = {k: int(v) for k, v in positions.items()}
        results = [r if (not r.accepted or _reduces(r.order, cur0.get(r.order.symbol, 0)))
                   else CheckResult(r.order, False, basket_reason) for r in results]
    return results
