"""Append-only research ledger / strategy graveyard (SPEC-03 §03.4; ML4T ch6, Hands-On ch9).

Every backtest is a trial. Counting trials is what makes the Deflated Sharpe Ratio honest.
"""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from quantfund.core.hashing import stable_hash
from quantfund.core.persist import Journal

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
    eval_window: tuple[str, str] | None = None  # dates the metrics were computed on (lifecycle overlap checks)
    evidence: str = "dev_backtest"  # synthetic | dev_backtest | holdout | shadow | canary | live
    prereg_hash: str | None = None
    exploratory: bool = False  # outside the preregistered grid: can never be locked
    survivorship_unsafe: bool = False  # data source drops dead companies (SPEC-17 §17.1): can never be locked
    run_id: str | None = None  # run bundle under runs/ (SPEC-19 §19.1); None for trials recorded before bundles
    trial_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    config_hash: str = ""
    git_rev: str = field(default_factory=_git_rev)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self):
        self.config_hash = self.config_hash or stable_hash(self.config)


class Ledger:
    """Append-only, hash-chained trial registry (SPEC-03 §03.4 + SPEC-11 §11.4/§11.9).

    Each trial is one ``trial`` event in a Journal, so the trial count that feeds the Deflated Sharpe cannot be
    edited silently. OOS daily returns are stored per trial (Parquet) so cohorts (effective K, PBO, Reality
    Check) can always be recomputed.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.journal = Journal(self.path)
        self.returns_dir = self.path.parent / (self.path.stem + "_returns")

    def record(self, trial: Trial, returns: pd.Series | None = None) -> str:
        if returns is not None:
            self.returns_dir.mkdir(parents=True, exist_ok=True)
            df = returns.rename("r").to_frame()
            df.index.name = "date"
            df.to_parquet(self.returns_dir / f"{trial.trial_id}.parquet")
        self.journal.append("trial", **asdict(trial))
        return trial.trial_id

    def trials(self, family: str | None = None) -> list[dict]:
        self.journal.validate()
        rows = [e["payload"] for e in self.journal.events("trial")]
        return [r for r in rows if family is None or r["family"] == family]

    def get(self, trial_id: str) -> dict:
        for r in self.trials():
            if r["trial_id"] == trial_id:
                return r
        raise KeyError(trial_id)

    def n_trials(self, family: str) -> int:
        return len(self.trials(family))

    def returns(self, trial_id: str) -> pd.Series:
        return pd.read_parquet(self.returns_dir / f"{trial_id}.parquet")["r"]

    def returns_matrix(self, family: str, exclude_exploratory: bool = False) -> pd.DataFrame:
        cols = {}
        for t in self.trials(family):
            if exclude_exploratory and t.get("exploratory"):
                continue
            f = self.returns_dir / f"{t['trial_id']}.parquet"
            if f.exists():
                cols[t["trial_id"]] = pd.read_parquet(f)["r"]
        return pd.DataFrame(cols)

    def cohort_report(self, family: str, r_bench: pd.Series | None = None) -> dict:
        from quantfund.research.selection import cohort_metrics

        R = self.returns_matrix(family)
        if R.shape[1] == 0:
            return {"raw_k": 0}
        return cohort_metrics(R, r_bench) | {"family": family}
