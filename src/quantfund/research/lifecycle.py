"""Research lifecycle: pre-registration, candidate sets and a one-shot holdout lock (SPEC-11 §11.5-11.6;
ML4T 3e `research/lifecycle.py`, Hands-On ch9).

First principle: humans are the largest overfitting channel. "Touch the holdout once" written in a document gets
broken; here it is enforced in code and persisted:

    DEVELOPMENT --lock(argmax of preregistered metric over a protocol-compatible candidate set)--> LOCKED
    LOCKED --run_holdout (once, ever; journaled BEFORE running so a crash still consumes it)--> HOLDOUT_PASSED | FAILED
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from datetime import date
from enum import StrEnum
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from quantfund.core.hashing import stable_hash
from quantfund.core.persist import Journal
from quantfund.research.ledger import Ledger


class LifecycleError(RuntimeError):
    pass


class Stage(StrEnum):
    DEVELOPMENT = "DEVELOPMENT"
    LOCKED = "LOCKED"
    HOLDOUT_PASSED = "HOLDOUT_PASSED"
    HOLDOUT_FAILED = "HOLDOUT_FAILED"


class Prereg(BaseModel):
    """Written BEFORE results are seen (validation protocol G0). Its hash is stamped on every trial."""

    family: str
    hypothesis: str
    mechanism: str
    intended_factors: list[str] = []
    dev_window: tuple[date, date]
    holdout_window: tuple[date, date]
    primary_metric: str = "dsr"  # "dsr" uses effective-K deflation over the candidate set
    decision_rules: dict[str, float] = Field(default_factory=lambda: {"min_sharpe": 0.5, "max_drawdown": -0.25})
    candidate_grid: dict[str, list] = {}

    @classmethod
    def load(cls, path: str | Path) -> Prereg:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    def hash(self) -> str:
        return stable_hash(self.model_dump(mode="json"))

    def in_grid(self, params: dict) -> bool:
        return all(params.get(k) in v for k, v in self.candidate_grid.items())

    def decide(self, metrics: dict) -> bool:
        r = self.decision_rules
        ok = metrics.get("sharpe", -1e9) >= r.get("min_sharpe", -1e9)
        return bool(ok and metrics.get("max_drawdown", 0.0) >= r.get("max_drawdown", -1.0))


PROTOCOL_IGNORED = {"name", "state_dir", "ledger_path", "version"}


def protocol_of(config: dict, comparable: frozenset[str]) -> dict:
    """Everything that must be identical for trials to be comparable (universe, costs, construction, overlay...)."""
    return {k: v for k, v in config.items() if k not in PROTOCOL_IGNORED and k not in comparable}


class CandidateSet(BaseModel):
    set_id: str
    family: str
    trial_ids: tuple[str, ...]
    protocol_hash: str
    comparable_fields: frozenset[str]
    prereg_hash: str

    @classmethod
    def create(cls, ledger: Ledger, trial_ids: list[str], prereg: Prereg,
               comparable_fields: frozenset[str] = frozenset({"params"})) -> CandidateSet:
        trials = [ledger.get(t) for t in trial_ids]
        if not trials:
            raise LifecycleError("empty candidate set")
        fams = {t["family"] for t in trials}
        if fams != {prereg.family}:
            raise LifecycleError(f"candidate set mixes families {fams} (prereg family {prereg.family})")
        protos = {stable_hash(protocol_of(t["config"], comparable_fields)) for t in trials}
        if len(protos) != 1:
            raise LifecycleError("protocol mismatch: candidates differ in non-comparable fields "
                                 "(declare them in comparable_fields to allow)")
        h0 = pd.Timestamp(prereg.holdout_window[0])
        for t in trials:
            if t.get("exploratory"):
                raise LifecycleError(f"{t['trial_id']} is exploratory (outside the prereg grid)")
            if t.get("survivorship_unsafe"):
                raise LifecycleError(f"{t['trial_id']} ran on a survivorship-unsafe data source (SPEC-17 §17.1)")
            if t.get("prereg_hash") != prereg.hash():
                raise LifecycleError(f"{t['trial_id']} was not run under this prereg")
            if t.get("evidence") != "dev_backtest":
                raise LifecycleError(f"{t['trial_id']} is not a development trial")
            w = t.get("eval_window")
            if not w or pd.Timestamp(w[1]) >= h0:
                raise LifecycleError(f"{t['trial_id']} evaluation window overlaps the holdout")
        ids = tuple(sorted(trial_ids))
        return cls(set_id=stable_hash([prereg.family, ids]), family=prereg.family, trial_ids=ids,
                   protocol_hash=protos.pop(), comparable_fields=comparable_fields, prereg_hash=prereg.hash())


class ResearchLock(BaseModel):
    lock_id: str
    family: str
    candidate_set_id: str
    selected_trial: str
    metric: str
    metric_values: dict[str, float]
    code_rev: str
    config_hash: str
    data_hash: str
    holdout_window: tuple[date, date]
    prereg_hash: str


def git_rev() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()


def git_dirty() -> bool:
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=5)
    return bool(out.stdout.strip())


def _metric(ledger: Ledger, cs: CandidateSet, metric: str) -> dict[str, float]:
    if metric == "dsr":
        from quantfund.research.selection import effective_trials
        from quantfund.research.stats import deflated_sharpe

        R = pd.DataFrame({t: ledger.returns(t) for t in cs.trial_ids}).dropna(how="all").fillna(0.0)
        k = effective_trials(R) if R.shape[1] > 1 else 1.0
        sr = R.mean() / R.std(ddof=1)
        v = float(sr.var(ddof=1)) if len(sr) > 1 else None
        return {t: deflated_sharpe(R[t], k, v) for t in cs.trial_ids}
    return {t: float(ledger.get(t)["metrics"][metric]) for t in cs.trial_ids}


class Lifecycle:
    def __init__(self, root: str | Path, ledger: Ledger, code_rev: Callable[[], str] = git_rev,
                 dirty: Callable[[], bool] = git_dirty, cutoffs: dict | None = None):
        self.root = Path(root)
        self.journal = Journal(self.root / "lifecycle.jsonl")
        self.ledger, self.code_rev, self.dirty = ledger, code_rev, dirty
        self.cutoffs = cutoffs  # model -> training cutoff (None: configs/agents/models.yaml)

    def _events(self, family: str, event: str) -> list[dict]:
        return [e["payload"] for e in self.journal.events(event) if e["payload"]["family"] == family]

    def state(self, family: str) -> Stage:
        done = self._events(family, "holdout_completed")
        if done:
            return Stage.HOLDOUT_PASSED if done[-1]["passed"] else Stage.HOLDOUT_FAILED
        if self._events(family, "holdout_started"):
            return Stage.HOLDOUT_FAILED  # started but never completed (crash): the holdout is consumed
        return Stage.LOCKED if self._events(family, "locked") else Stage.DEVELOPMENT

    def get_lock(self, family: str) -> ResearchLock:
        locks = self._events(family, "locked")
        if not locks:
            raise LifecycleError(f"no lock for family {family}")
        return ResearchLock.model_validate(locks[-1]["lock"])

    def lock(self, cs: CandidateSet, prereg: Prereg, selected_trial: str | None = None) -> ResearchLock:
        if self.state(cs.family) != Stage.DEVELOPMENT:
            raise LifecycleError(f"family {cs.family} is already {self.state(cs.family)}: one lock per family")
        if cs.prereg_hash != prereg.hash():
            raise LifecycleError("candidate set was built under a different prereg")
        from quantfund.core.model_registry import contamination

        unsafe = [t for t in cs.trial_ids if self.ledger.get(t).get("survivorship_unsafe")]
        if unsafe:  # SPEC-17 §17.1: a universe without dead companies cannot support a verdict
            raise LifecycleError(f"survivorship-unsafe trials in the candidate set: {unsafe[:3]}")
        bad = []
        for tid in cs.trial_ids:  # SPEC-13 §13.5: an agent trial evaluated on pre-cutoff dates measures memory
            tr = self.ledger.get(tid)
            why = contamination(tr["config"].get("strategy", ""), tr["eval_window"][0], self.cutoffs)
            if why:
                bad.append(f"{tid}: {why}")
        if bad:
            raise LifecycleError("contaminated agent trials in the candidate set: " + "; ".join(bad[:3]))
        vals = _metric(self.ledger, cs, prereg.primary_metric)
        best = max(vals, key=vals.get)
        if selected_trial is not None and selected_trial != best:
            raise LifecycleError(f"{selected_trial} is not the argmax of {prereg.primary_metric} (best: {best})")
        if self.dirty():
            raise LifecycleError("working tree is dirty: commit before locking")
        t = self.ledger.get(best)
        lk = ResearchLock(lock_id=stable_hash([cs.set_id, best, prereg.hash()]), family=cs.family,
                          candidate_set_id=cs.set_id, selected_trial=best, metric=prereg.primary_metric,
                          metric_values=vals, code_rev=self.code_rev(), config_hash=t["config_hash"],
                          data_hash=t["data_hash"], holdout_window=prereg.holdout_window, prereg_hash=prereg.hash())
        self.journal.append("locked", family=cs.family, lock=lk.model_dump(mode="json"))
        return lk

    def run_holdout(self, family: str, fn: Callable[[ResearchLock], dict], prereg: Prereg,
                    config_hash: str, data_hash: str) -> dict:
        st = self.state(family)
        if st != Stage.LOCKED:
            raise LifecycleError(f"holdout for {family} not runnable in state {st} (it runs exactly once)")
        lk = self.get_lock(family)
        if self.dirty():
            raise LifecycleError("working tree is dirty at holdout time")
        if self.code_rev() != lk.code_rev:
            raise LifecycleError("code changed since the lock")
        if config_hash != lk.config_hash or data_hash != lk.data_hash:
            raise LifecycleError("config or data changed since the lock")
        from quantfund.core.model_registry import contamination

        strat = self.ledger.get(lk.selected_trial)["config"].get("strategy", "")
        if why := contamination(strat, prereg.holdout_window[0], self.cutoffs):
            raise LifecycleError(f"holdout refused: {why}")
        if prereg.hash() != lk.prereg_hash:
            raise LifecycleError("prereg changed since the lock")
        self.journal.append("holdout_started", family=family, lock_id=lk.lock_id)  # consumed from here on
        metrics = fn(lk)
        passed = prereg.decide(metrics)
        self.journal.append("holdout_completed", family=family, lock_id=lk.lock_id, passed=passed,
                            metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
        return {"passed": passed, "metrics": metrics, "lock": lk}
