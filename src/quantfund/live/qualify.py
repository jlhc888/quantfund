"""Paper-qualification gate (SPEC-08 §08.10): an executable checklist that must pass before a LIVE approval.

Drills run in throw-away state directories against the target venue factory:
  1. broker contract suite                         (AC-08.2.1)
  2. 20 fault scenarios (reject / timeouts / disconnect / bad echo × 4 positions) — after each, a restart must
     end with no duplicate submission and a consistent journal (AC-08.2.2, AC-08.9.1)
  3. kill-switch drills at every level, then reset
  4. HALT-sentinel drill
  5. forward sessions in the real state directory: ≥ N completed runs with zero reconciliation breaks
The report is canonical JSON with a sha256 that a LIVE approval must reference.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from quantfund.core.config import FundConfig
from quantfund.data.panel import Panel
from quantfund.execution.broker import FaultyVenue, PaperBroker
from quantfund.execution.contract import broker_contract_checks
from quantfund.live.runner import StateStore, run_daily
from quantfund.risk.killswitch import KillLevel, KillSwitch

QUIET = {"printer": lambda *_: None}
FAULT_KINDS = ("reject", "timeout_before_accept", "timeout_after_accept", "disconnect", "bad_echo")


def _tmp_cfg(cfg: FundConfig) -> FundConfig:
    return cfg.model_copy(update={"state_dir": tempfile.mkdtemp(prefix="qf-qualify-")})


def _fault_drill(cfg: FundConfig, panel: Panel, factory: Callable[[], PaperBroker], kind: str, n: int) -> tuple[bool, str]:
    c = _tmp_cfg(cfg)
    inner = factory()
    venue = FaultyVenue(inner, {n: kind})
    d = panel.dates[-1]
    first = run_daily(c, panel, venue, d, **QUIET)
    inner.connect()
    second = run_daily(c, panel, inner, d, **QUIET)  # restart against the healthy venue
    st = StateStore(c.state_dir)
    st.journal.validate()
    submitted = [e["payload"]["coid"] for e in st.journal.events("order_submitted")]
    if len(submitted) != len(set(submitted)):
        return False, f"duplicate journaled submissions after {kind}@{n}"
    if len(inner._orders) != len(set(inner._orders)):
        return False, "duplicate orders at venue"
    if kind == "bad_echo":
        ok = KillSwitch(Path(c.state_dir) / "killswitch.json").level >= KillLevel.CANCEL_ORDERS
        return ok, f"{first.status} -> {second.status}; kill switch latched={ok}"
    ok = second.status in ("traded", "trade", "hold", "skipped_already_logged") and not st.pending_intents()
    return ok, f"{first.status} -> {second.status}"


def _kill_drill(cfg: FundConfig, panel: Panel, factory, level: KillLevel) -> tuple[bool, str]:
    c = _tmp_cfg(cfg)
    broker = factory()
    st = StateStore(c.state_dir)
    st.killswitch.trip(level, "qualification drill", by="qualify")
    out = run_daily(c, panel, broker, panel.dates[-1], **QUIET)
    expected = {KillLevel.PAUSE_SIGNALS: {"halted_preflight"}, KillLevel.CANCEL_ORDERS: {"halted_preflight"},
                KillLevel.FLATTEN: {"flatten", "traded", "hold"}, KillLevel.SHUTDOWN: {"shutdown"}}[level]
    st.killswitch.reset("qualify", "drill complete")
    non_reducing = level == KillLevel.FLATTEN and bool(broker.positions())  # started flat: nothing may be opened
    return out.status in expected and not non_reducing and not st.killswitch.tripped, out.status


def run_qualification(cfg: FundConfig, panel: Panel, factory: Callable[[], PaperBroker],
                      real_state_dir: str | None = None, min_sessions: int = 60) -> dict:
    checks: list[dict] = []
    for name, ok, detail in broker_contract_checks(factory):
        checks.append({"group": "contract", "name": name, "ok": ok, "detail": detail})
    for kind in FAULT_KINDS:
        for n in (1, 2, 3, 4):
            ok, detail = _fault_drill(cfg, panel, factory, kind, n)
            checks.append({"group": "fault", "name": f"{kind}@{n}", "ok": ok, "detail": detail})
    for level in (KillLevel.PAUSE_SIGNALS, KillLevel.CANCEL_ORDERS, KillLevel.FLATTEN, KillLevel.SHUTDOWN):
        ok, detail = _kill_drill(cfg, panel, factory, level)
        checks.append({"group": "kill_switch", "name": level.name, "ok": ok, "detail": detail})
    c = _tmp_cfg(cfg)
    StateStore(c.state_dir).halt_file.write_text("drill")
    halted = run_daily(c, panel, factory(), panel.dates[-1], **QUIET).status == "halt_sentinel"
    checks.append({"group": "halt", "name": "halt_sentinel", "ok": halted, "detail": ""})
    if real_state_dir:
        st = StateStore(real_state_dir)
        sessions = len(st.journal.events("run_completed"))
        breaks = len(st.journal.events("recon_break"))
        checks.append({"group": "forward", "name": "paper_sessions", "ok": sessions >= min_sessions and breaks == 0,
                       "detail": f"{sessions} completed sessions (need {min_sessions}), {breaks} recon breaks"})
    else:
        checks.append({"group": "forward", "name": "paper_sessions", "ok": False, "detail": "no state dir given"})
    report = {"config_hash": cfg.config_hash(), "created_at": datetime.now(UTC).isoformat(),
              "passed": all(x["ok"] for x in checks), "n_checks": len(checks), "checks": checks}
    report["sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    return report
