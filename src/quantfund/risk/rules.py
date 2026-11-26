"""Event-driven risk rules wired to the kill switch (SPEC-08 §08.5; StockSharp IRiskRule→RiskActions, ml4t-live).

Pre-trade checks see the book an order would create; some risks are only visible AFTER events: a day's loss, a
run of rejects, slippage drifting away from the model. Each rule maps a metric to a KillLevel action, can run in
``dry_run`` (log only) while its false-positive rate is calibrated, and its breach latches the kill switch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantfund.risk.killswitch import KillLevel


@dataclass
class RiskContext:
    equity: pd.Series  # NAV at each completed close, including today's
    journal: list[dict] = field(default_factory=list)  # all journal events
    tca: pd.DataFrame | None = None  # per-fill TCA (execution.tca.fill_tca)


@dataclass(frozen=True)
class RuleBreach:
    rule: str
    action: KillLevel
    detail: str
    dry_run: bool = False


@dataclass(frozen=True)
class DailyLossRule:
    threshold: float = -0.03
    action: KillLevel = KillLevel.PAUSE_SIGNALS
    dry_run: bool = False
    name: str = "daily_loss"

    def evaluate(self, ctx: RiskContext) -> RuleBreach | None:
        e = ctx.equity.dropna()
        if len(e) >= 2 and (r := e.iloc[-1] / e.iloc[-2] - 1) <= self.threshold:
            return RuleBreach(self.name, self.action, f"daily return {r:.2%} <= {self.threshold:.2%}", self.dry_run)
        return None


@dataclass(frozen=True)
class DrawdownHaltRule:
    threshold: float = -0.20
    action: KillLevel = KillLevel.FLATTEN
    dry_run: bool = False
    name: str = "drawdown_halt"

    def evaluate(self, ctx: RiskContext) -> RuleBreach | None:
        e = ctx.equity.dropna()
        if len(e) and (dd := e.iloc[-1] / e.cummax().iloc[-1] - 1) <= self.threshold:
            return RuleBreach(self.name, self.action, f"drawdown {dd:.2%} <= {self.threshold:.2%}", self.dry_run)
        return None


@dataclass(frozen=True)
class RejectStreakRule:
    k: int = 3
    action: KillLevel = KillLevel.CANCEL_ORDERS
    dry_run: bool = False
    name: str = "reject_streak"

    def evaluate(self, ctx: RiskContext) -> RuleBreach | None:
        outcomes = [e["event"] for e in ctx.journal if e["event"] in ("order_submitted", "order_rejected")]
        if len(outcomes) >= self.k and all(o == "order_rejected" for o in outcomes[-self.k:]):
            return RuleBreach(self.name, self.action, f"{self.k} consecutive broker rejects", self.dry_run)
        return None


@dataclass(frozen=True)
class SlippageRule:
    z: float = 3.0
    n: int = 10
    action: KillLevel = KillLevel.PAUSE_SIGNALS
    dry_run: bool = False
    name: str = "slippage"

    def evaluate(self, ctx: RiskContext) -> RuleBreach | None:
        if ctx.tca is None or len(ctx.tca) < self.n:
            return None
        x = ctx.tca["excess_bps"].iloc[-self.n:].to_numpy(float)
        sd = x.std(ddof=1)
        t = x.mean() / (sd / np.sqrt(len(x))) if sd > 0 else (np.inf if x.mean() > 0 else 0.0)
        if x.mean() > 0 and t > self.z:
            return RuleBreach(self.name, self.action, f"realised cost {x.mean():.1f} bps over model (t={t:.1f}) "
                              f"over the last {self.n} fills", self.dry_run)
        return None


@dataclass(frozen=True)
class ContractViolationRule:
    action: KillLevel = KillLevel.CANCEL_ORDERS
    dry_run: bool = False
    name: str = "contract_violation"

    def evaluate(self, ctx: RiskContext) -> RuleBreach | None:
        last_done = max((i for i, e in enumerate(ctx.journal) if e["event"] == "run_completed"), default=-1)
        if any(e["event"] == "contract_violation" for e in ctx.journal[last_done + 1:]):
            return RuleBreach(self.name, self.action, "broker answer did not echo a request", self.dry_run)
        return None


def default_rules(daily_loss: float = -0.03, drawdown: float = -0.20, reject_streak: int = 3,
                  slippage_z: float = 3.0, slippage_n: int = 10, dry_run: bool = False) -> list:
    return [DailyLossRule(daily_loss, dry_run=dry_run), DrawdownHaltRule(drawdown, dry_run=dry_run),
            RejectStreakRule(reject_streak, dry_run=dry_run), SlippageRule(slippage_z, slippage_n, dry_run=dry_run),
            ContractViolationRule(dry_run=dry_run)]


def evaluate_rules(rules: list, ctx: RiskContext) -> list[RuleBreach]:
    return [b for r in rules if (b := r.evaluate(ctx)) is not None]
