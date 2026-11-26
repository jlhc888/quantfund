"""Agents are strategies (SPEC-13 §13.5): an agent variant is a C2 scores function, a ledger trial in family
``agent:{agent_id}``, and goes through G1-G4 like any other strategy — evaluated only after its model's
training cutoff (enforced by ``core.model_registry`` in the research lock, the holdout, approvals and promotion).

The model is called only at rebalance dates and only when a name's snapshot changes (prompt cache), which keeps
cross-sectional breadth affordable (~4 information changes per name per year with quarterly filings).
"""

from __future__ import annotations

import pandas as pd

from quantfund.agents.cache import PromptCache
from quantfund.agents.llm import LLMClient
from quantfund.agents.memory import PredictionLedger
from quantfund.agents.runner import Budget, UsageStats, run_agent
from quantfund.agents.schema import AgentSignal, AgentSpec
from quantfund.agents.snapshot import FundamentalSnapshotBuilder
from quantfund.core.calendar import close_time_utc, next_session
from quantfund.core.model_registry import load_cutoffs


def month_end_sessions(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Same rule as portfolio.rebalance_dates('monthly'): the next exchange session falls in a new month."""
    if not len(dates):
        return dates
    nxt = pd.DatetimeIndex([*dates[1:], next_session(dates[-1])])
    return dates[dates.to_period("M") != nxt.to_period("M")]


def make_agent_strategy(spec: AgentSpec, llm: LLMClient, cache: PromptCache, cutoffs: dict | None = None,
                        budget: Budget | None = None, masked: bool = False, enforce_cutoff: bool = True,
                        mode: str = "backtest", ledger: PredictionLedger | None = None):
    from quantfund.agents.gate import gate_v2

    cut = load_cutoffs() if cutoffs is None else cutoffs

    def strategy(panel, p: dict) -> pd.DataFrame:
        stats = UsageStats()
        bench = p.get("benchmark", "BENCH")
        builder = FundamentalSnapshotBuilder(panel, masked=masked)
        names = [s for s in panel.symbols if s != bench]
        out = pd.DataFrame(float("nan"), index=panel.dates, columns=panel.symbols)
        rejections: dict[str, int] = {}
        opens = panel.field("open", adjusted=True)
        mem = ledger if spec.memory else None
        for t in month_end_sessions(panel.dates):
            if mem is not None:
                mem.resolve(opens.loc[:t], benchmark=bench)
            dt = close_time_utc(t)
            items, facts = [], {}
            for s in names:
                snap = builder(t, s)
                if snap is None:
                    continue
                ctx = PredictionLedger.render(mem.past_context(spec.agent_id, s, dt)) if mem is not None else ""
                items.append(run_agent(spec, snap, llm, cache, budget, stats, ctx))
                facts[s] = snap.facts()
            sc, rej, _ = gate_v2(items, set(names), dt.to_pydatetime(), cut, builder.evidence, facts, mode,
                                 spec.min_conviction, enforce_cutoff)
            for r in rej:
                rejections[r.reason] = rejections.get(r.reason, 0) + 1
            if mem is not None:
                for it in items:
                    if isinstance(it, AgentSignal):
                        mem.record(it, panel.dates)
            out.loc[t, sc.index] = sc.to_numpy()
        strategy.last_report = {"strategy": spec.strategy_name, "usage": stats.to_dict(), "rejections": rejections,
                                "enforce_cutoff": enforce_cutoff, "masked": masked}
        return out

    strategy.__name__ = spec.strategy_name
    strategy.__doc__ = (f"LLM agent {spec.agent_id} ({spec.model_id}, prompt {spec.prompt_version}). Output is a "
                        "score proposal only; gated for evidence, timing, grounding and contamination.")
    strategy.last_report = {}
    return strategy
