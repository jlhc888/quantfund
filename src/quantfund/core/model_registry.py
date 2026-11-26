"""LLM model registry and contamination rule (SPEC-13 §13.5). Cross-cutting (``core``) so that research,
governance and the agent layer all enforce the same rule without importing each other.

A language model remembers what happened before its training cutoff, so a backtest of an agent on any date at
or before the cutoff measures memory, not skill. Rule: an agent strategy may only be EVALUATED (and therefore
locked, holdout-tested or approved) on a window that starts strictly after the cutoff of the model that produced
it. An unknown cutoff counts as contaminated.

Agent strategy names: ``agent:{agent_id}@{prompt_version}:{model_id}``.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

DEFAULT_PATH = Path("configs/agents/models.yaml")
NAME_RE = re.compile(r"^agent:(?P<agent>[^@]+)@(?P<version>[^:]+):(?P<model>.+)$")


class ContaminationError(RuntimeError):
    pass


def load_cutoffs(path: str | Path = DEFAULT_PATH) -> dict[str, date]:
    p = Path(path)
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text()) or {}
    return {k: pd.Timestamp(v["training_cutoff"]).date() for k, v in (raw.get("models") or {}).items()
            if v and v.get("training_cutoff")}


def agent_strategy_name(agent_id: str, prompt_version: str, model_id: str) -> str:
    return f"agent:{agent_id}@{prompt_version}:{model_id}"


def parse_agent_strategy(name: str) -> dict | None:
    m = NAME_RE.match(name or "")
    return m.groupdict() if m else None


def contamination(strategy: str, window_start, cutoffs: dict[str, date] | None = None) -> str | None:
    """None if ``strategy`` is not an agent, or its evaluation window starts after its model's cutoff; else the
    reason it is contaminated."""
    info = parse_agent_strategy(strategy)
    if info is None:
        return None
    cutoffs = load_cutoffs() if cutoffs is None else cutoffs
    cut = cutoffs.get(info["model"])
    if cut is None:
        return f"model {info['model']!r} has no registered training cutoff (treated as contaminated)"
    start = pd.Timestamp(window_start).date()
    if start <= cut:
        return f"evaluation window starts {start} on or before {info['model']} training cutoff {cut}"
    return None


def assert_uncontaminated(strategy: str, window_start, cutoffs: dict[str, date] | None = None) -> None:
    if (why := contamination(strategy, window_start, cutoffs)) is not None:
        raise ContaminationError(why)
