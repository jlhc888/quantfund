"""Control panel actions, preferences and notes (SPEC-16 §16.2).

First principle: the panel tightens freely, loosens deliberately, and never trades.
  * tighten  (trip kill switch, write HALT, revoke approval): operator + reason;
  * loosen   (reset kill switch, remove HALT): operator + reason + the strategy name typed back;
  * preview  (dry-run of the daily run): no lock, no journal;
  * CLI only (grant approval, real run-daily, lock, holdout): refused here, and the refusal is audited.
Every attempt, refused or not, is appended to a hash-chained audit journal before the action, then its outcome.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from quantfund.core.config import FundConfig
from quantfund.core.persist import AtomicJSON, Journal, atomic_write_text
from quantfund.risk.killswitch import KillLevel, KillSwitch

CLI_ONLY = {
    "grant_approval": "quantfund approve --stage <shadow|paper|live> --by <you> [--report-sha256 <qualification>]",
    "run_daily": "quantfund run-daily --config <config>",
    "lock": "quantfund lock --config <config>",
    "holdout": "quantfund holdout --config <config>",
}
MIN_REASON = 8


class ControlRefused(Exception):
    pass


def _audit(cfg: FundConfig) -> Journal:
    return Journal(Path(cfg.state_dir) / "control_audit.jsonl")


def _require(operator: str, reason: str) -> None:
    if not operator or not operator.strip():
        raise ControlRefused("operator name is required")
    if not reason or len(reason.strip()) < MIN_REASON:
        raise ControlRefused(f"a reason of at least {MIN_REASON} characters is required")


def _run(cfg: FundConfig, action: str, operator: str, reason: str, fn, confirm: str | None = None,
         needs_confirm: bool = False, **detail) -> dict:
    """Audit the attempt, validate, act, audit the outcome. Refusals are audited and re-raised."""
    aid = uuid.uuid4().hex[:12]
    j = _audit(cfg)
    j.append("control_attempt", id=aid, action=action, operator=operator or "", reason=reason or "",
             strategy=cfg.strategy, **detail)
    try:
        _require(operator, reason)
        if needs_confirm and (confirm or "").strip() != cfg.strategy:
            raise ControlRefused(f"type the strategy name '{cfg.strategy}' to confirm")
        result = fn() or {}
    except ControlRefused as e:
        j.append("control_refused", id=aid, action=action, why=str(e))
        raise
    except Exception as e:  # noqa: BLE001 — an action that fails is recorded, then surfaced
        j.append("control_failed", id=aid, action=action, error=f"{type(e).__name__}: {e}")
        raise
    j.append("control_done", id=aid, action=action, result=result)
    return result


def _ks(cfg: FundConfig) -> KillSwitch:
    return KillSwitch(Path(cfg.state_dir) / "killswitch.json")


# ------------------------------------------------------------------ tighten
def trip_kill(cfg: FundConfig, level: str | KillLevel, operator: str, reason: str) -> dict:
    lvl = KillLevel[level] if isinstance(level, str) else KillLevel(level)
    if lvl == KillLevel.CLEAR:
        raise ControlRefused("tripping to CLEAR is a reset; use reset_kill")

    def go():
        _ks(cfg).trip(lvl, reason, by=f"dashboard:{operator}")
        return _ks(cfg).status()

    return _run(cfg, "trip_kill", operator, reason, go, level=lvl.name)


def set_halt(cfg: FundConfig, operator: str, reason: str) -> dict:
    p = Path(cfg.state_dir) / "HALT"

    def go():
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(p, f"{datetime.now(UTC).isoformat()} {operator}: {reason}\n")
        return {"halt": str(p)}

    return _run(cfg, "set_halt", operator, reason, go)


def revoke_approval(cfg: FundConfig, operator: str, reason: str) -> dict:
    from quantfund.live.governance import ApprovalStore

    def go():
        st = ApprovalStore(cfg.state_dir)
        if st.current() is None:
            raise ControlRefused("there is no current approval to revoke")
        st.revoke(by=f"dashboard:{operator}", reason=reason)
        return {"revoked": True}

    return _run(cfg, "revoke_approval", operator, reason, go)


# ------------------------------------------------------------------ loosen
def reset_kill(cfg: FundConfig, operator: str, reason: str, confirm: str) -> dict:
    def go():
        if not _ks(cfg).tripped:
            raise ControlRefused("the kill switch is not tripped")
        _ks(cfg).reset(f"dashboard:{operator}", reason)
        return _ks(cfg).status()

    return _run(cfg, "reset_kill", operator, reason, go, confirm=confirm, needs_confirm=True)


def clear_halt(cfg: FundConfig, operator: str, reason: str, confirm: str) -> dict:
    p = Path(cfg.state_dir) / "HALT"

    def go():
        if not p.exists():
            raise ControlRefused("there is no HALT sentinel")
        text = p.read_text().strip()
        p.unlink()
        return {"removed": text[:200]}

    return _run(cfg, "clear_halt", operator, reason, go, confirm=confirm, needs_confirm=True)


# ------------------------------------------------------------------ CLI only
def refuse(cfg: FundConfig, action: str, operator: str = "", why: str = "") -> str:
    """Record that a CLI-only action was requested from the panel; return the command to run instead."""
    cmd = CLI_ONLY.get(action, "quantfund --help")
    j = _audit(cfg)
    aid = uuid.uuid4().hex[:12]
    j.append("control_attempt", id=aid, action=action, operator=operator, reason=why, strategy=cfg.strategy)
    j.append("control_refused", id=aid, action=action, why=f"CLI only: {cmd}")
    return cmd


# ------------------------------------------------------------------ preview
def dry_run_preview(cfg: FundConfig, panel=None, as_of: str | None = None) -> dict:
    """run_daily(dry_run=True) against an in-memory copy of the paper broker: no lock, no journal, no save."""
    from quantfund.execution.broker import PaperBroker
    from quantfund.live import run_daily
    from quantfund.pipeline import cost_model, load_panel

    panel = panel if panel is not None else load_panel(cfg)
    if not Path(cfg.state_dir).exists():
        return {"status": "no_state", "detail": f"{cfg.state_dir} does not exist yet; run `quantfund run-daily` "
                "once from the CLI"}
    bpath = Path(cfg.state_dir) / "paper_broker.json"
    broker = PaperBroker(cfg.initial_capital, cost_model(cfg), state_path=bpath if bpath.exists() else None,
                         fill_mode="next_open")
    broker.store = None  # state loaded, then unbound: the preview can never save the venue
    d = as_of or str(panel.dates[-1].date())
    out = run_daily(cfg, panel, broker, d, dry_run=True, printer=lambda *_: None)
    return {"status": out.status, "as_of": out.as_of, "detail": out.detail}


# ------------------------------------------------------------------ preferences
CADENCES = ("daily", "weekly", "off")
AREAS = ("system", "run", "orders", "risk", "governance", "research", "costs", "data", "book")


@dataclass
class Preferences:
    topics: dict[str, str] = field(default_factory=lambda: dict.fromkeys(AREAS, "daily"))
    updated_by: str = ""
    updated_at: str = ""

    @classmethod
    def load(cls, root: str | Path = "state/dashboard") -> Preferences:
        p = Path(root) / "preferences.json"
        if not p.exists():
            return cls()
        d = AtomicJSON(p).read({})
        prefs = cls()
        prefs.topics.update({k: v for k, v in d.get("topics", {}).items() if v in CADENCES})
        prefs.updated_by, prefs.updated_at = d.get("updated_by", ""), d.get("updated_at", "")
        return prefs

    def save(self, operator: str, root: str | Path = "state/dashboard") -> None:
        if not operator.strip():
            raise ControlRefused("operator name is required")
        bad = {k: v for k, v in self.topics.items() if v not in CADENCES}
        if bad:
            raise ControlRefused(f"unknown cadence: {bad}")
        Path(root).mkdir(parents=True, exist_ok=True)
        self.updated_by, self.updated_at = operator, datetime.now(UTC).isoformat()
        AtomicJSON(Path(root) / "preferences.json").save(
            {"topics": self.topics, "updated_by": self.updated_by, "updated_at": self.updated_at})


def filter_items(items: list, prefs: Preferences, view: str = "daily") -> list:
    """Apply topic cadences to brief items. ACT is never hidden. WATCH is never hidden (an 'off' topic still shows
    WATCH, and 'weekly' only defers INFO/OK). INFO and OK follow the cadence: 'off' hides them, 'weekly' shows them
    only in the weekly view."""
    from quantfund.live.brief import Severity

    out = []
    for i in items:
        sev = i.severity if isinstance(i.severity, Severity) else Severity[str(i.severity)]
        cad = prefs.topics.get(i.area, "daily")
        if sev >= Severity.WATCH or cad == "daily" or (cad == "weekly" and view == "weekly"):
            out.append(i)
    return out


# ------------------------------------------------------------------ notes
PRIORITIES = ("High", "Medium", "Low")


class Notes:
    """Notes library on a hash-chained journal: note_created / note_updated / note_closed / note_reopened."""

    def __init__(self, root: str | Path = "state/dashboard"):
        self.path = Path(root) / "notes.jsonl"

    def _j(self) -> Journal:
        return Journal(self.path)

    def create(self, title: str, by: str, body: str = "", labels: list[str] | None = None, priority: str = "Medium",
               strategy: str | None = None, anchor_date: str | None = None) -> str:
        if not title.strip() or not by.strip():
            raise ControlRefused("a note needs a title and an author")
        if priority not in PRIORITIES:
            raise ControlRefused(f"priority must be one of {PRIORITIES}")
        nid = uuid.uuid4().hex[:10]
        self._j().append("note_created", id=nid, title=title.strip(), body=body, labels=sorted(set(labels or [])),
                         priority=priority, strategy=strategy, anchor_date=anchor_date, by=by)
        return nid

    def update(self, nid: str, by: str, **changes) -> None:
        allowed = {"title", "body", "labels", "priority", "strategy", "anchor_date"}
        bad = set(changes) - allowed
        if bad:
            raise ControlRefused(f"cannot change {sorted(bad)}")
        if nid not in self.all():
            raise ControlRefused(f"unknown note {nid}")
        self._j().append("note_updated", id=nid, by=by, changes=changes)

    def close(self, nid: str, by: str) -> None:
        self._j().append("note_closed", id=nid, by=by)

    def reopen(self, nid: str, by: str) -> None:
        self._j().append("note_reopened", id=nid, by=by)

    def all(self) -> dict[str, dict]:
        from quantfund.dashboard.data import read_journal

        notes: dict[str, dict] = {}
        for e in read_journal(self.path):
            p, ev = e["payload"], e["event"]
            if ev == "note_created":
                notes[p["id"]] = {k: v for k, v in p.items()} | {"status": "open", "created_at": e["ts"],
                                                                 "updated_at": e["ts"], "seq": e["seq"]}
            elif p.get("id") in notes:
                n = notes[p["id"]]
                n["updated_at"] = e["ts"]
                if ev == "note_updated":
                    n.update(p["changes"])
                elif ev == "note_closed":
                    n["status"] = "closed"
                elif ev == "note_reopened":
                    n["status"] = "open"
        return notes


class Watchlist:
    """Watchlist symbols on a hash-chained journal (SPEC-21 §21.6): watch_added / watch_removed, audited by name."""

    def __init__(self, root: str | Path = "state/dashboard"):
        self.path = Path(root) / "watchlist.jsonl"

    @staticmethod
    def _norm(symbol: str) -> str:
        s = (symbol or "").strip().upper()
        if not s or len(s) > 15 or not all(ch.isalnum() or ch in ".-^=" for ch in s):
            raise ControlRefused(f"not a ticker: {symbol!r}")
        return s

    def add(self, symbol: str, by: str, note: str = "") -> str:
        if not by.strip():
            raise ControlRefused("adding to the watchlist needs your name")
        s = self._norm(symbol)
        if s not in self.symbols():
            Journal(self.path).append("watch_added", symbol=s, by=by.strip(), note=note)
        return s

    def remove(self, symbol: str, by: str) -> None:
        if not by.strip():
            raise ControlRefused("removing from the watchlist needs your name")
        s = self._norm(symbol)
        if s in self.symbols():
            Journal(self.path).append("watch_removed", symbol=s, by=by.strip())

    def entries(self) -> dict[str, dict]:
        from quantfund.dashboard.data import read_journal

        out: dict[str, dict] = {}
        for e in read_journal(self.path):
            p = e["payload"]
            if e["event"] == "watch_added":
                out[p["symbol"]] = {"by": p["by"], "added": e["ts"][:10], "note": p.get("note", "")}
            elif e["event"] == "watch_removed":
                out.pop(p["symbol"], None)
        return out

    def symbols(self) -> list[str]:
        return sorted(self.entries())
