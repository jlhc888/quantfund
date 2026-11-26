"""Append-only research ledger / strategy graveyard (SPEC-03 §03.4; ML4T ch6, Hands-On ch9).

Every backtest is a trial. Counting trials is what makes the Deflated Sharpe Ratio honest.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from quantfund.core.hashing import stable_hash

Decision = Literal["explore", "promote", "reject", "graveyard"]


def _git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or "nogit"
    except Exception:  # pragma: no cover
        return "nogit"


@dataclass
class Trial:
    family: str
    hypothesis: str
    config: dict[str, Any]
    metrics: dict[str, Any]
    decision: Decision = "explore"
    data_hash: str = ""
    seed: int | None = None
    supersedes: str | None = None
    trial_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    config_hash: str = ""
    git_rev: str = field(default_factory=_git_rev)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self):
        self.config_hash = self.config_hash or stable_hash(self.config)


class Ledger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, trial: Trial) -> str:
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(trial), default=str) + "\n")
        return trial.trial_id

    def trials(self, family: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        return [r for r in rows if family is None or r["family"] == family]

    def n_trials(self, family: str) -> int:
        return len(self.trials(family))
