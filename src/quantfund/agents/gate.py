"""Gate for LLM-agent research signals (SPEC-04 §04.6, extended by SPEC-13 §13.1, §13.3, §13.7). Lives in the agent
layer (L3) so agents never import ``signals``; ``quantfund.signals.agent_gate`` re-exports it.

Agents PROPOSE; deterministic systems dispose. An agent signal becomes, at most, a *score* that enters the
normal portfolio/risk stack — never a weight or an order. Uncited, unresolvable, future-dated, contaminated
(pre-training-cutoff), ungrounded, out-of-universe or low-conviction proposals are rejected with a reason.
ABSTAIN ≠ FLAT: an abstention is NaN (no information), FLAT is 0.0 (a view).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from quantfund.agents.grounding import check_claims
from quantfund.agents.schema import Abstain, AgentSignal
from quantfund.data.evidence import EvidenceStore, evidence_rejection

__all__ = ["Abstain", "AgentSignal", "Rejection", "SIGN", "abstention_warnings", "blend", "gate", "gate_v2"]


class Rejection(BaseModel):
    signal: AgentSignal
    reason: str
    detail: str = ""


SIGN = {"LONG": 1.0, "FLAT": 0.0, "SHORT": -1.0}


def _basic(s: AgentSignal, universe: set[str], as_of: date, model_cutoffs: dict[str, date],
           min_conviction: int) -> str | None:
    if s.as_of > as_of:
        return "FUTURE_DATED"
    if s.symbol not in universe:
        return "NOT_IN_UNIVERSE"
    if not s.evidence:
        return "INSUFFICIENT_EVIDENCE"
    if s.model_id not in model_cutoffs:
        return "UNREGISTERED_MODEL"
    if s.as_of <= model_cutoffs[s.model_id]:
        return "CONTAMINATED_BEFORE_CUTOFF"
    if s.conviction < min_conviction:
        return "LOW_CONVICTION"
    return None


def gate(
    signals: list[AgentSignal],
    universe: set[str],
    as_of: date,
    model_cutoffs: dict[str, date],
    min_conviction: int = 60,
) -> tuple[pd.Series, list[Rejection]]:
    """SPEC-04 gate (kept for compatibility): (scores, rejections)."""
    scores: dict[str, float] = {}
    rejected: list[Rejection] = []
    for s in signals:
        reason = _basic(s, universe, as_of, model_cutoffs, min_conviction)
        if reason:
            rejected.append(Rejection(signal=s, reason=reason))
        else:
            scores[s.symbol] = SIGN[s.direction] * s.conviction / 100
    return pd.Series(scores, dtype=float, name=pd.Timestamp(as_of)), rejected


def gate_v2(
    items: list[AgentSignal | Abstain],
    universe: set[str],
    decision_time: datetime,
    model_cutoffs: dict[str, date],
    evidence: EvidenceStore,
    facts: dict[str, dict[str, float]] | None = None,
    mode: Literal["backtest", "live"] = "backtest",
    min_conviction: int = 60,
    enforce_cutoff: bool = True,
) -> tuple[pd.Series, list[Rejection], list[Abstain]]:
    """SPEC-13 gate: (scores, rejections, abstentions). Adds evidence resolution/timing (§13.1) and numeric
    grounding against each symbol's snapshot facts (§13.7). Abstentions map to NaN; rejected signals are absent.
    ``enforce_cutoff=False`` is for DEVELOPMENT contamination studies only — such scores are never evidence."""
    as_of = pd.Timestamp(decision_time).tz_convert("America/New_York").date()
    scores: dict[str, float] = {}
    rejected: list[Rejection] = []
    abstained: list[Abstain] = []
    cut = model_cutoffs if enforce_cutoff else {k: date.min for k in model_cutoffs}
    for it in items:
        if isinstance(it, Abstain):
            abstained.append(it)
            scores[it.symbol] = np.nan
            continue
        reason = _basic(it, universe, as_of, cut, min_conviction)
        detail = ""
        if reason is None:
            reason = evidence_rejection(it.evidence, evidence, decision_time, mode)
        if reason is None and facts is not None:
            bad = check_claims(it.claims, facts.get(it.symbol, {}))
            if bad:
                reason, detail = "UNGROUNDED_NUMBER", "; ".join(bad[:3])
        if reason:
            rejected.append(Rejection(signal=it, reason=reason, detail=detail))
        else:
            scores[it.symbol] = SIGN[it.direction] * it.conviction / 100
    return pd.Series(scores, dtype=float, name=pd.Timestamp(as_of)), rejected, abstained


def blend(agent_scores: dict[str, pd.Series], k_min: int = 1, dispersion_max: float | None = None) -> pd.Series:
    """NaN-aware mean across agents (abstentions do not dilute), scored only where ≥ k_min agents voted.
    Optional dispersion shrinkage replaces debate: mean · (1 − dispersion / dispersion_max), floored at 0 shrink."""
    df = pd.DataFrame(agent_scores)
    n = df.notna().sum(axis=1)
    mean = df.mean(axis=1, skipna=True)
    if dispersion_max is not None:
        disp = df.std(axis=1, ddof=0, skipna=True).fillna(0.0)
        mean = mean * (1 - (disp / dispersion_max).clip(upper=1.0))
    return mean.where(n >= k_min)


def abstention_warnings(stats_by_agent: dict[str, dict], threshold: float = 0.30) -> list[str]:
    """Preflight WARN when an agent abstains on more than ``threshold`` of its items in a day (§13.3)."""
    return [f"agent {a}: abstention rate {s['abstain_rate']:.0%} > {threshold:.0%}"
            for a, s in stats_by_agent.items() if s.get("abstain_rate", 0.0) > threshold]
