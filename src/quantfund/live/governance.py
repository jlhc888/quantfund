"""Approvals and the promotion ladder SHADOW → PAPER → LIVE (SPEC-08 §08.4; QuantHedgeFund governance TTL,
Vibe-Trading mandate consent expiry, ml4t-live execution modes).

First principle: the only evidence immune to backtest-construction bias is a forward record produced by the
production code path itself. Promotion therefore requires N forward sessions with the same fill model as the
backtest, and every stage is an EXPIRING approval tied to an exact config hash — so a changed config, an expired
approval or a paper approval pointed at a live account all stop trading.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from quantfund.core.persist import Journal
from quantfund.execution.broker import IdentityMismatch, Mode
from quantfund.risk.limits import RiskLimits


class Approval(BaseModel):
    strategy: str
    version: str
    config_hash: str
    stage: Mode
    approved_by: str
    approved_at: datetime
    expires_at: datetime
    lock_id: str | None = None  # research lock (SPEC-11 §11.6)
    ledger_trial_id: str | None = None
    caps: RiskLimits | None = None  # stage-specific stricter limits
    monitoring_report_sha256: str | None = None
    notes: str = ""


class ApprovalStore:
    def __init__(self, state_dir: str | Path):
        self.journal = Journal(Path(state_dir) / "approvals.jsonl")

    def grant(self, a: Approval) -> None:
        self.journal.append("approval_granted", approval=a.model_dump(mode="json"))

    def revoke(self, by: str, reason: str) -> None:
        self.journal.append("approval_revoked", by=by, reason=reason)

    def current(self) -> Approval | None:
        cur = None
        for e in self.journal.events():
            if e["event"] == "approval_granted":
                cur = Approval.model_validate(e["payload"]["approval"])
            elif e["event"] == "approval_revoked":
                cur = None
        return cur


def approval_required(cfg, broker) -> bool:
    """Real money always needs an approval; shadow/paper only when the config says so."""
    return getattr(broker, "mode", None) == Mode.LIVE or cfg.governance.require_approval


def check_approval(store: ApprovalStore, cfg, broker, now: datetime | None = None,
                   lifecycle_state=None, cutoffs: dict | None = None) -> tuple[bool, str, Approval | None]:
    now = now or datetime.now(UTC)
    from quantfund.core.model_registry import contamination

    if why := contamination(cfg.strategy, now, cutoffs):  # SPEC-13 §13.5: never trade an agent on pre-cutoff dates
        return False, f"agent contamination: {why}", None
    a = store.current()
    if a is None:
        return False, "no current approval", None
    if a.config_hash != cfg.config_hash():
        return False, f"config hash {cfg.config_hash()} != approved {a.config_hash}", a
    if now >= a.expires_at:
        return False, f"approval expired at {a.expires_at.isoformat()}", a
    try:
        broker.assert_mode(a.stage)
    except IdentityMismatch as e:
        return False, f"identity: {e}", a
    if cfg.governance.require_research_lock:
        st = lifecycle_state() if lifecycle_state else None
        if st != "HOLDOUT_PASSED":
            return False, f"research lock state {st} (need HOLDOUT_PASSED)", a
    return True, f"{a.stage.value} approved by {a.approved_by} until {a.expires_at.date()}", a


def new_approval(cfg, stage: Mode, approved_by: str, days: int = 90, **kw) -> Approval:
    now = datetime.now(UTC)
    return Approval(strategy=cfg.strategy, version=cfg.version, config_hash=cfg.config_hash(), stage=stage,
                    approved_by=approved_by, approved_at=now, expires_at=now + timedelta(days=days), **kw)


PROMOTION_CRITERIA = {
    Mode.SHADOW: {"min_sessions": 60, "min_realization": 0.5, "max_incidents": 0, "max_recon_breaks": 0},
    Mode.PAPER: {"min_sessions": 60, "max_cost_ratio": 1.5, "max_incidents": 0, "max_recon_breaks": 0},
}


def promotion_report(journal_events: list[dict], stage: Mode, backtest_sharpe: float | None = None,
                     cost_ratio: float | None = None, parity_ok: bool | None = None, strategy: str = "",
                     cutoffs: dict | None = None) -> dict:
    """Machine-checked inputs for promoting FROM ``stage`` to the next one. For an agent strategy, sessions on or
    before its model's training cutoff are not evidence (SPEC-13 §13.5) and make the report ineligible."""
    from quantfund.core.model_registry import contamination

    done = [e["payload"] for e in journal_events if e["event"] == "run_completed"]
    contaminated = contamination(strategy, done[0]["as_of"], cutoffs) if done and strategy else None
    navs = np.array([d["nav_after"] for d in done], float)
    rets = navs[1:] / navs[:-1] - 1 if len(navs) > 1 else np.array([])
    live_sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(252)) if len(rets) > 2 and rets.std(ddof=1) > 0 else float("nan")
    incidents = sum(1 for e in journal_events if e["event"] == "run_halted" and e["payload"].get("reason") != "preflight")
    incidents += sum(1 for e in journal_events if e["event"] in ("contract_violation", "rule_breach"))
    breaks = sum(1 for e in journal_events if e["event"] == "recon_break")
    realization = live_sharpe / backtest_sharpe if backtest_sharpe and np.isfinite(live_sharpe) else float("nan")
    c = PROMOTION_CRITERIA.get(stage, {})
    checks = {"sessions": len(done) >= c.get("min_sessions", 0), "incidents": incidents <= c.get("max_incidents", 0),
              "recon_breaks": breaks <= c.get("max_recon_breaks", 0)}
    if "min_realization" in c:
        checks["realization"] = bool(np.isfinite(realization) and realization >= c["min_realization"])
        checks["parity"] = bool(parity_ok)
    if "max_cost_ratio" in c:
        checks["cost_ratio"] = bool(cost_ratio is not None and cost_ratio <= c["max_cost_ratio"])
    if (strategy or "").startswith("agent:"):
        checks["post_cutoff"] = contaminated is None
    return {"stage": stage.value, "sessions": len(done), "live_sharpe": live_sharpe, "realization": realization,
            "incidents": incidents, "recon_breaks": breaks, "cost_ratio": cost_ratio, "checks": checks,
            "contamination": contaminated,
            "eligible": all(checks.values())}
