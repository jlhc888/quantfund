"""Agent mandate and human review (SPEC-13 §13.8). Autonomy tier: PROPOSE.

Structural breaches (outside the universe, a disallowed action, an expired mandate) → DENY.
Quantitative breaches (sleeve gross, name weight over cap) → PAUSE for human review.
Review triggers (low confidence, conflicting agents, large weight change, data-quality flag, every new short)
put items in a human queue with an SLA; nothing in the queue trades until a human clears it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from quantfund.agents.schema import AgentSignal


class AgentMandate(BaseModel):
    universe: set[str]
    max_sleeve_gross: float
    max_name_weight: float
    allowed_actions: set[str] = {"LONG", "FLAT", "SHORT"}
    expires_at: datetime
    approved_by: str


class ReviewItem(BaseModel):
    symbol: str
    trigger: Literal["LOW_CONFIDENCE", "AGENT_CONFLICT", "LARGE_WEIGHT_CHANGE", "DATA_QUALITY", "NEW_SHORT"]
    detail: str
    due_by: datetime


class MandateDecision(BaseModel):
    status: Literal["OK", "PAUSE", "DENY"]
    reasons: list[str] = []
    denied: list[str] = []  # symbols whose proposals are structurally refused
    review: list[ReviewItem] = []


def evaluate_mandate(m: AgentMandate, signals: list[AgentSignal], weights: pd.Series, prev: pd.Series | None = None,
                     now: datetime | None = None, low_conviction: int = 65, big_change: float = 0.02,
                     dq_flags: set[str] | None = None, sla: timedelta = timedelta(hours=12)) -> MandateDecision:
    now = now or datetime.now(UTC)
    prev = prev if prev is not None else pd.Series(0.0, index=weights.index)
    reasons, denied, review = [], [], []
    if now >= m.expires_at:
        return MandateDecision(status="DENY", reasons=[f"mandate expired {m.expires_at.isoformat()}"])
    for s in signals:
        if s.symbol not in m.universe:
            denied.append(s.symbol)
            reasons.append(f"{s.symbol}: outside the mandate universe")
        elif s.direction not in m.allowed_actions:
            denied.append(s.symbol)
            reasons.append(f"{s.symbol}: action {s.direction} not allowed")
    status = "DENY" if denied else "OK"
    gross = float(weights.abs().sum())
    if gross > m.max_sleeve_gross + 1e-12:
        status = "PAUSE" if status == "OK" else status
        reasons.append(f"sleeve gross {gross:.3f} > cap {m.max_sleeve_gross:.3f}")
    over = weights[weights.abs() > m.max_name_weight + 1e-12]
    if len(over):
        status = "PAUSE" if status == "OK" else status
        reasons.append(f"{len(over)} name(s) over the {m.max_name_weight:.1%} cap: {', '.join(over.index[:5])}")
    due = now + sla
    by_sym: dict[str, set[str]] = {}
    for s in signals:
        by_sym.setdefault(s.symbol, set()).add(s.direction)
        if s.conviction < low_conviction:
            review.append(ReviewItem(symbol=s.symbol, trigger="LOW_CONFIDENCE", detail=f"conviction {s.conviction}",
                                     due_by=due))
    for sym, dirs in by_sym.items():
        if {"LONG", "SHORT"} <= dirs:
            review.append(ReviewItem(symbol=sym, trigger="AGENT_CONFLICT", detail="agents disagree", due_by=due))
    idx = weights.index.union(prev.index)
    w, p = weights.reindex(idx).fillna(0.0), prev.reindex(idx).fillna(0.0)
    for sym in idx[(w - p).abs() > big_change]:
        review.append(ReviewItem(symbol=sym, trigger="LARGE_WEIGHT_CHANGE", detail=f"{p[sym]:+.3f} -> {w[sym]:+.3f}",
                                 due_by=due))
    for sym in idx[(w < 0) & (p >= 0)]:
        review.append(ReviewItem(symbol=sym, trigger="NEW_SHORT", detail=f"new short {w[sym]:+.3f}", due_by=due))
    for sym in sorted(dq_flags or set()):
        review.append(ReviewItem(symbol=sym, trigger="DATA_QUALITY", detail="data-quality flag", due_by=due))
    return MandateDecision(status=status, reasons=reasons, denied=sorted(set(denied)), review=review)
