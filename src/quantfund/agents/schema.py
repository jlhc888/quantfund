"""Typed agent I/O (SPEC-13 §13.2-§13.3, §13.7). An agent can only ever emit a SCORE proposal or ABSTAIN."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric: str
    value: float


class AgentOutput(BaseModel):
    """What the model must return (validated; constrained decoding via JSON schema)."""

    model_config = ConfigDict(extra="forbid")
    direction: Literal["LONG", "FLAT", "SHORT"]
    conviction: int = Field(ge=0, le=100)
    horizon_days: int = Field(gt=0, le=252)
    thesis: str = Field(max_length=2000)
    claims: list[Claim] = []
    evidence: list[str] = []


OUTPUT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "direction": {"type": "string", "enum": ["LONG", "FLAT", "SHORT"]},
        "conviction": {"type": "integer"},
        "horizon_days": {"type": "integer"},
        "thesis": {"type": "string"},
        "claims": {"type": "array", "items": {
            "type": "object", "properties": {"metric": {"type": "string"}, "value": {"type": "number"}},
            "required": ["metric", "value"], "additionalProperties": False}},
        "evidence": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["direction", "conviction", "horizon_days", "thesis", "claims", "evidence"],
    "additionalProperties": False,
}


class AgentSignal(BaseModel):
    symbol: str
    as_of: date
    direction: Literal["LONG", "FLAT", "SHORT"]
    conviction: int = Field(ge=0, le=100)
    horizon_days: int = Field(gt=0)
    thesis: str
    evidence: list[str] = []
    model_id: str
    prompt_hash: str
    trace_id: str
    claims: list[Claim] = []
    agent_id: str = ""


class Abstain(BaseModel):
    """ABSTAIN ≠ FLAT: an abstention is missing information (NaN), FLAT is a view (0.0)."""

    symbol: str
    as_of: date
    agent_id: str
    reason: Literal["LLM_ERROR", "PARSE_ERROR", "INSUFFICIENT_DATA", "TIMEOUT"]
    detail: str = ""


class AgentSpec(BaseModel):
    agent_id: str
    model_id: str
    prompt_version: str
    system_prompt: str
    snapshot_kind: str = "fundamental"
    memory: bool = False  # SPEC-13 §13.4: off by default; turning it on is a different agent version (trial)
    min_conviction: int = 60

    @property
    def strategy_name(self) -> str:
        from quantfund.core.model_registry import agent_strategy_name

        mem = "+mem" if self.memory else ""
        return agent_strategy_name(self.agent_id, self.prompt_version + mem, self.model_id)
