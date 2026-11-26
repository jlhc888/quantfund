"""Gate for LLM-agent research signals (SPEC-04 §04.6; AI Agents ch8/ch12, ML4T ch24).

Agents PROPOSE; deterministic systems dispose. An agent signal becomes, at most, a *score* that enters the
normal portfolio/risk stack — never a weight or an order. Uncited, contaminated (pre-training-cutoff),
out-of-universe or low-conviction proposals are rejected with a reason.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field


class AgentSignal(BaseModel):
    symbol: str
    as_of: date
    direction: Literal["LONG", "FLAT", "SHORT"]
    conviction: int = Field(ge=0, le=100)
    horizon_days: int = Field(gt=0)
    thesis: str
    evidence: list[str] = []
    model_id: str
    prompt_hash: str
    trace_id: str


class Rejection(BaseModel):
    signal: AgentSignal
    reason: str


SIGN = {"LONG": 1.0, "FLAT": 0.0, "SHORT": -1.0}


def gate(
    signals: list[AgentSignal],
    universe: set[str],
    as_of: date,
    model_cutoffs: dict[str, date],
    min_conviction: int = 60,
) -> tuple[pd.Series, list[Rejection]]:
    scores: dict[str, float] = {}
    rejected: list[Rejection] = []
    for s in signals:
        reason = None
        if s.as_of > as_of:
            reason = "FUTURE_DATED"
        elif s.symbol not in universe:
            reason = "NOT_IN_UNIVERSE"
        elif not s.evidence:
            reason = "INSUFFICIENT_EVIDENCE"
        elif s.model_id not in model_cutoffs:
            reason = "UNREGISTERED_MODEL"
        elif s.as_of <= model_cutoffs[s.model_id]:
            reason = "CONTAMINATED_BEFORE_CUTOFF"
        elif s.conviction < min_conviction:
            reason = "LOW_CONVICTION"
        if reason:
            rejected.append(Rejection(signal=s, reason=reason))
        else:
            scores[s.symbol] = SIGN[s.direction] * s.conviction / 100
    return pd.Series(scores, dtype=float, name=pd.Timestamp(as_of)), rejected
