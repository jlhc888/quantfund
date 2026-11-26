"""Latched, persisted kill switch (SPEC-05 §05.8; ML4T ch25 SafeBroker latch, ch26).

Once tripped it stays tripped across restarts until an operator resets it with a reason. Every event is
appended to an audit log. The switch is independent of the components it controls.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import IntEnum
from pathlib import Path

from quantfund.core.persist import AtomicJSON


class KillLevel(IntEnum):
    CLEAR = 0
    PAUSE_SIGNALS = 1
    CANCEL_ORDERS = 2
    FLATTEN = 3
    SHUTDOWN = 4


class KillSwitch:
    def __init__(self, state_path: str | Path):
        self.path = Path(state_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.path.with_suffix(".audit.jsonl")

    def _read(self) -> dict:
        # AtomicJSON: a torn/tampered latch raises CorruptStateError (fail closed, never silently reset)
        return AtomicJSON(self.path).read({"level": 0, "reason": "", "since": None})

    @property
    def level(self) -> KillLevel:
        return KillLevel(self._read()["level"])

    @property
    def tripped(self) -> bool:
        return self.level > KillLevel.CLEAR

    def status(self) -> dict:
        s = self._read()
        s["level_name"] = KillLevel(s["level"]).name
        return s

    def _audit(self, event: dict) -> None:
        with self.audit_path.open("a") as f:
            f.write(json.dumps(event) + "\n")

    def trip(self, level: KillLevel, reason: str, by: str = "system") -> None:
        cur = self.level
        new = max(cur, KillLevel(level))  # never downgrade by tripping
        now = datetime.now(UTC).isoformat()
        AtomicJSON(self.path).save({"level": int(new), "reason": reason, "since": now, "by": by})
        self._audit({"event": "trip", "level": new.name, "reason": reason, "by": by, "at": now})

    def reset(self, operator: str, reason: str) -> None:
        if not operator or not reason:
            raise ValueError("reset requires operator and reason")
        now = datetime.now(UTC).isoformat()
        AtomicJSON(self.path).save({"level": 0, "reason": "", "since": None})
        self._audit({"event": "reset", "by": operator, "reason": reason, "at": now})
