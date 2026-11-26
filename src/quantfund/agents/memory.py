"""PIT-bounded agent memory and the falsifiable prediction ledger (SPEC-13 §13.4).

Every signal is a dated, falsifiable prediction. It is RESOLVED only when its outcome bar is public:
``resolved_at`` = knowledge time of the horizon-end bar. ``past_context(as_of)`` returns only predictions resolved
STRICTLY before ``as_of`` — so the context at decision date d can never contain an outcome from d or later
(TradingAgents' counter-example feeds realised future returns into past decisions).
Memory is off by default; turning it on is a separate agent version and a separate trial.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from pydantic import BaseModel

from quantfund.agents.schema import AgentSignal
from quantfund.core.calendar import close_time_utc


class AgentPrediction(BaseModel):
    signal: AgentSignal
    decision_time: datetime
    horizon_end: datetime  # session date (midnight) of the bar that resolves the prediction
    resolved_at: datetime | None = None
    realized_ret: float | None = None
    benchmark_ret: float | None = None
    outcome: str | None = None  # hit | miss | neutral


class PredictionLedger:
    def __init__(self):
        self.items: list[AgentPrediction] = []

    def record(self, sig: AgentSignal, sessions: pd.DatetimeIndex) -> AgentPrediction:
        d = pd.Timestamp(sig.as_of)
        pos = sessions.searchsorted(d, side="right")  # first session after the decision (trade at its open)
        end = sessions[min(pos + sig.horizon_days, len(sessions) - 1)]
        p = AgentPrediction(signal=sig, decision_time=close_time_utc(d).to_pydatetime(),
                            horizon_end=end.to_pydatetime())
        self.items.append(p)
        return p

    def resolve(self, opens: pd.DataFrame, benchmark: str | None = None) -> int:
        """Next-open convention: return from the open after the decision to the open of horizon_end."""
        n = 0
        for p in self.items:
            if p.resolved_at is not None:
                continue
            s, d = p.signal.symbol, pd.Timestamp(p.signal.as_of)
            end = pd.Timestamp(p.horizon_end).tz_localize(None)
            if s not in opens.columns or end not in opens.index:
                continue
            after = opens.index[opens.index > d]
            if not len(after) or after[0] >= end:
                continue
            r = float(opens.at[end, s] / opens.at[after[0], s] - 1)
            b = float(opens.at[end, benchmark] / opens.at[after[0], benchmark] - 1) if benchmark in opens else 0.0
            if not np.isfinite(r):
                continue
            sign = {"LONG": 1, "SHORT": -1, "FLAT": 0}[p.signal.direction]
            excess = r - b
            p.realized_ret, p.benchmark_ret = r, b
            p.outcome = "neutral" if sign == 0 else ("hit" if sign * excess > 0 else "miss")
            p.resolved_at = close_time_utc(end).to_pydatetime()
            n += 1
        return n

    def past_context(self, agent_id: str, symbol: str | None, as_of: datetime, n: int = 5) -> list[AgentPrediction]:
        t = pd.Timestamp(as_of)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        out = [p for p in self.items if p.resolved_at is not None and pd.Timestamp(p.resolved_at) < t
               and p.signal.agent_id == agent_id and (symbol is None or p.signal.symbol == symbol)]
        return sorted(out, key=lambda p: p.resolved_at)[-n:]

    @staticmethod
    def render(context: list[AgentPrediction]) -> str:
        """Date-free summary for the prompt (dates would hint at what happened next)."""
        return "\n".join(f"- {p.signal.direction} conviction {p.signal.conviction}: {p.outcome} "
                         f"(excess {(p.realized_ret or 0) - (p.benchmark_ret or 0):+.2%})" for p in context)
