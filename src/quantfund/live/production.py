"""The production pointer (SPEC-19 §19.5): which locked, approved run is live, as numbered versions.

``<state_dir>/production.jsonl`` is a hash-chained journal. Each ``promote`` or ``rollback`` appends a version
(v1, v2, …) naming a run bundle and its config hash; nothing is ever rewritten. The live loop trades only the config
the current version names.

Promotion is refused unless the evidence chain is complete:
bundle → its trial is the selected trial of a research lock that PASSED its holdout → the data includes dead
companies → the code was clean → a current, unexpired approval covers exactly this config.

Rollback re-points to the version that was current before the current one (an undo stack: each entry records its
``previous`` version). It needs no approval, because it only re-points to something that was approved before, but
the daily run still checks the approval and config hash, so trading resumes only once the config file and the
approval match the rolled-back version (``export_config`` writes that config back out).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import yaml

from quantfund.core.persist import Journal

FILE = "production.jsonl"


class ProductionError(RuntimeError):
    pass


class Production:
    def __init__(self, state_dir: str | Path):
        self.path = Path(state_dir) / FILE

    @property
    def journal(self) -> Journal:
        return Journal(self.path)

    def versions(self) -> list[dict]:
        if not self.path.exists():
            return []
        self.journal.validate()
        return [e["payload"] for e in self.journal.events("version")]

    def current(self) -> dict | None:
        vs = self.versions()
        return vs[-1] if vs else None

    def get(self, version: int) -> dict:
        for v in self.versions():
            if v["version"] == version:
                return v
        raise ProductionError(f"no production version v{version}")

    def exists(self) -> bool:
        return self.path.exists() and bool(self.versions())

    def _append(self, entry: dict) -> dict:
        self.journal.append("version", **entry)
        return self.current()

    # ------------------------------------------------------------------------------------------------ promote
    def promote_checks(self, cfg, bundle: Path, ledger, lifecycle, approvals, dirty: bool,
                       now: datetime | None = None) -> tuple[list[str], dict]:
        """Every reason the bundle cannot be promoted (empty list = promotable), and the facts gathered."""
        # ``lifecycle`` is passed in (live must not import research): state() returns a StrEnum, get_lock() raises
        now = now or datetime.now(UTC)
        bad, facts = [], {}
        mpath = Path(bundle) / "manifest.json"
        if not mpath.exists():
            return [f"no run bundle at {bundle}"], facts
        m = json.loads(mpath.read_text())
        facts |= {"run_id": m["run_id"], "trial_id": m.get("trial_id"), "config_hash": m.get("config_hash")}
        if m.get("config_hash") != cfg.config_hash():
            bad.append(f"bundle config hash {m.get('config_hash')} != config file {cfg.config_hash()}")
        if m.get("survivorship_unsafe"):
            bad.append("bundle data drops delisted companies (survivorship_unsafe)")
        if m.get("code_dirty"):
            bad.append("bundle was produced from uncommitted code")
        if dirty:
            bad.append("working tree is dirty: commit before promoting")
        try:
            trial = ledger.get(m.get("trial_id"))
        except Exception:  # noqa: BLE001
            trial = None
            bad.append(f"trial {m.get('trial_id')} is not in the ledger")
        if trial is not None:
            fam = trial["family"]
            facts["family"] = fam
            if trial.get("survivorship_unsafe") and "survivorship_unsafe" not in " ".join(bad):
                bad.append("trial is survivorship_unsafe")
            st = str(lifecycle.state(fam))
            if st != "HOLDOUT_PASSED":
                bad.append(f"research family '{fam}' is {st} (need HOLDOUT_PASSED)")
            try:
                lk = lifecycle.get_lock(fam)
                facts["lock_id"] = lk.lock_id
                if lk.selected_trial != trial["trial_id"]:
                    bad.append(f"trial {trial['trial_id']} is not the locked selection ({lk.selected_trial})")
            except Exception:  # noqa: BLE001 — LifecycleError: no lock
                bad.append(f"research family '{fam}' has no lock")
        a = approvals.current()
        if a is None:
            bad.append("no current approval")
        else:
            facts["approval"] = {"stage": a.stage.value, "approved_by": a.approved_by,
                                 "expires_at": a.expires_at.isoformat()}
            if a.config_hash != cfg.config_hash():
                bad.append(f"approval is for config {a.config_hash}, not {cfg.config_hash()}")
            if now >= a.expires_at:
                bad.append(f"approval expired at {a.expires_at.isoformat()}")
            if a.lock_id and facts.get("lock_id") and a.lock_id != facts["lock_id"]:
                bad.append(f"approval names lock {a.lock_id}, the family's lock is {facts['lock_id']}")
        cur = self.current()
        if cur and cur["run_id"] == m["run_id"]:
            bad.append(f"run {m['run_id']} is already production v{cur['version']}")
        return bad, facts

    def promote(self, cfg, bundle: Path, ledger, lifecycle, approvals, by: str, reason: str, dirty: bool,
                now: datetime | None = None) -> dict:
        if not by.strip() or not reason.strip():
            raise ProductionError("promotion needs --by and --reason")
        bad, facts = self.promote_checks(cfg, bundle, ledger, lifecycle, approvals, dirty, now)
        if bad:
            raise ProductionError("promotion refused:\n  - " + "\n  - ".join(bad))
        cur = self.current()
        return self._append({
            "version": (cur["version"] if cur else 0) + 1, "kind": "promote", "previous": cur["version"] if cur else None,
            "strategy": cfg.strategy, "run_id": facts["run_id"], "config_hash": facts["config_hash"],
            "trial_id": facts["trial_id"], "family": facts["family"], "lock_id": facts.get("lock_id"),
            "approval": facts["approval"], "by": by, "at": (now or datetime.now(UTC)).isoformat(), "reason": reason})

    # ------------------------------------------------------------------------------------------------ rollback
    def rollback(self, by: str, reason: str, now: datetime | None = None) -> dict:
        if not by.strip() or not reason.strip():
            raise ProductionError("rollback needs --by and --reason")
        cur = self.current()
        if cur is None:
            raise ProductionError("nothing to roll back: no production version")
        if cur.get("previous") is None:
            raise ProductionError(f"v{cur['version']} has no earlier version to roll back to")
        target = self.get(cur["previous"])
        keep = {k: target[k] for k in ("strategy", "run_id", "config_hash", "trial_id", "family", "lock_id", "approval")}
        return self._append({"version": cur["version"] + 1, "kind": "rollback", "previous": target.get("previous"),
                             "rolled_back_from": cur["version"], "restores": target["version"], **keep, "by": by,
                             "at": (now or datetime.now(UTC)).isoformat(), "reason": reason})


def export_config(bundle: str | Path, out: str | Path) -> Path:
    """Write the config stored in a run bundle's manifest (a production version's run) to ``out`` as YAML."""
    m = json.loads((Path(bundle) / "manifest.json").read_text())
    Path(out).write_text(yaml.safe_dump(m["config"], sort_keys=False))
    return Path(out)


def production_check(cfg, broker, state_dir: str | Path) -> tuple[bool, str] | None:
    """Preflight input for the daily run. Applies to LIVE always (real money trades only a promoted, holdout-passed
    run) and to any mode once something has been promoted for this state folder; ``None`` otherwise, so paper
    setups keep SPEC-08's rules until their first promotion. PAPER and LIVE fail closed on a missing version or a
    config mismatch; SHADOW records it and continues."""
    from quantfund.execution.broker import Mode

    p = Production(state_dir)
    mode = getattr(broker, "mode", None)
    if not (mode == Mode.LIVE or p.exists()):
        return None
    cur = p.current()
    if cur is None:
        why = "no production version (promote a locked, approved run first)"
    elif cur["config_hash"] != cfg.config_hash():
        why = f"config {cfg.config_hash()} is not production v{cur['version']} ({cur['config_hash']})"
    else:
        return True, f"production v{cur['version']} (run {cur['run_id']})"
    return (True, f"{why} — shadow: logged, continuing") if mode == Mode.SHADOW else (False, why)
