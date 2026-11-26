"""Fill-aware reconciliation (SPEC-08 §08.3; fixes defect D4).

Compare BELIEF with REPORT:
    belief  = last confirmed snapshot  + journaled fills since  (+ orders we know are still working)
    report  = broker positions now     (+ broker's open orders)
The old check (persisted positions vs broker positions) halts on every name after the first overnight fill.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from quantfund.execution.orders import Fill


@dataclass
class ReconReport:
    clean: bool
    position_breaks: list[tuple[str, int, int]] = field(default_factory=list)  # (symbol, expected, broker)
    unknown_orders: list[str] = field(default_factory=list)  # working at broker, never journaled by us
    missing_orders: list[str] = field(default_factory=list)  # journaled as working, broker doesn't have them
    unexplained_fills: list[Fill] = field(default_factory=list)  # fills with no journaled coid ("override")
    ca_suspected: list[str] = field(default_factory=list)  # breaks explained by a corporate action
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.clean:
            return "clean" + (f" ({'; '.join(self.notes)})" if self.notes else "")
        parts = []
        for name in ("position_breaks", "unknown_orders", "missing_orders", "unexplained_fills"):
            if v := getattr(self, name):
                parts.append(f"{name}={len(v)}")
        parts += self.notes
        return ", ".join(parts) + (f" (first break: {self.position_breaks[0]})" if self.position_breaks else "")


def expected_positions(snapshot: dict[str, int], fills: Iterable[Fill],
                       ca_ratios: dict[str, float] | None = None) -> dict[str, int]:
    exp = {k: int(v) for k, v in snapshot.items()}
    for s, r in (ca_ratios or {}).items():  # split ratio applied to the snapshot before the fills
        if s in exp:
            exp[s] = round(exp[s] * r)
    for f in fills:
        exp[f.symbol] = exp.get(f.symbol, 0) + int(f.qty)
    return {k: v for k, v in exp.items() if v != 0}


def reconcile_book(
    snapshot: dict[str, int],
    fills_since: list[Fill],
    broker_positions: dict[str, int],
    broker_open_coids: set[str],
    journal_submitted_coids: set[str],
    journal_filled_coids: set[str],
    ca_symbols: set[str] = frozenset(),
    tol: int = 0,
) -> ReconReport:
    known = set(journal_submitted_coids)
    unexplained = [f for f in fills_since if f.client_order_id not in known]
    exp = expected_positions(snapshot, fills_since)
    breaks, ca = [], []
    for s in sorted(set(exp) | set(broker_positions)):
        e, b = exp.get(s, 0), int(broker_positions.get(s, 0))
        if abs(e - b) > tol:
            (ca if s in ca_symbols and not any(f.symbol == s for f in unexplained) else breaks).append(s)
    pos_breaks = [(s, exp.get(s, 0), int(broker_positions.get(s, 0))) for s in breaks]
    journal_open = known - set(journal_filled_coids) - {f.client_order_id for f in fills_since}
    unknown = sorted(set(broker_open_coids) - known)
    missing = sorted(journal_open - set(broker_open_coids))
    clean = not (pos_breaks or unknown or missing or unexplained)
    return ReconReport(clean, pos_breaks, unknown, missing, unexplained, ca)
