"""Snapshot → prompt → cached record → AgentSignal | Abstain (SPEC-13 §13.2, §13.3, §13.9).

Determinism and cost: the model is called only when the prompt (i.e. the information set) changes; replays read
the cache. A parse failure gets exactly one retry, then ``Abstain(PARSE_ERROR)`` with the raw answer stored. A
daily budget is enforced: once spent, every further item abstains (``LLM_ERROR``) — nothing degrades silently.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd
from pydantic import ValidationError

from quantfund.agents.cache import PromptCache, PromptRecord, prompt_key
from quantfund.agents.llm import LLMClient
from quantfund.agents.schema import OUTPUT_JSON_SCHEMA, Abstain, AgentOutput, AgentSignal, AgentSpec

RETRY_NOTE = "\n\nYour previous answer did not match the required JSON schema. Return only valid JSON."


@dataclass
class Budget:
    max_calls: int | None = None
    max_usd: float | None = None
    calls: int = 0
    usd: float = 0.0

    def exhausted(self) -> bool:
        return (self.max_calls is not None and self.calls >= self.max_calls) or \
            (self.max_usd is not None and self.usd >= self.max_usd)

    def charge(self, usage: dict) -> None:
        self.calls += 1
        self.usd += float(usage.get("cost_usd", 0.0))


@dataclass
class UsageStats:
    """Per-agent run card: calls, cache hits, tokens, dollars, abstentions by reason."""

    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    signals: int = 0
    abstentions: dict = field(default_factory=dict)

    def add_usage(self, u: dict) -> None:
        self.calls += 1
        self.input_tokens += int(u.get("input_tokens", 0))
        self.output_tokens += int(u.get("output_tokens", 0))
        self.usd += float(u.get("cost_usd", 0.0))

    @property
    def abstain_rate(self) -> float:
        n = self.signals + sum(self.abstentions.values())
        return sum(self.abstentions.values()) / n if n else 0.0

    @property
    def hit_rate(self) -> float:
        n = self.calls + self.cache_hits
        return self.cache_hits / n if n else 0.0

    def to_dict(self) -> dict:
        return {"calls": self.calls, "cache_hits": self.cache_hits, "hit_rate": round(self.hit_rate, 4),
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "usd": round(self.usd, 6),
                "signals": self.signals, "abstentions": dict(self.abstentions),
                "abstain_rate": round(self.abstain_rate, 4)}


def _parse(text: str) -> tuple[dict | None, str | None]:
    try:
        return AgentOutput.model_validate(json.loads(text)).model_dump(), None
    except (ValueError, ValidationError) as e:
        return None, str(e)[:500]


def _abstain(stats: UsageStats | None, snap, spec: AgentSpec, reason: str, detail: str = "") -> Abstain:
    if stats is not None:
        stats.abstentions[reason] = stats.abstentions.get(reason, 0) + 1
    return Abstain(symbol=snap.symbol, as_of=pd.Timestamp(snap.as_of).date(), agent_id=spec.agent_id, reason=reason,
                   detail=detail)


def run_agent(spec: AgentSpec, snapshot, llm: LLMClient, cache: PromptCache, budget: Budget | None = None,
              stats: UsageStats | None = None, context: str = "") -> AgentSignal | Abstain:
    if snapshot is None:
        raise ValueError("no snapshot")
    system = spec.system_prompt
    user = snapshot.render() + (("\n\nYour past resolved predictions:\n" + context) if context else "")
    key = prompt_key(spec.agent_id, spec.model_id, spec.prompt_version, system, user)
    rec = cache.get(key)
    if rec is not None:
        if stats is not None:
            stats.cache_hits += 1
    else:
        if budget is not None and budget.exhausted():
            return _abstain(stats, snapshot, spec, "LLM_ERROR", "daily budget exhausted")
        try:
            resp = llm.complete(system, user, OUTPUT_JSON_SCHEMA)
        except Exception as e:  # noqa: BLE001 — any client failure is an abstention, never a guess
            return _abstain(stats, snapshot, spec, "LLM_ERROR", str(e)[:200])
        usage = dict(resp.usage)
        if budget is not None:
            budget.charge(usage)
        if stats is not None:
            stats.add_usage(usage)
        parsed, err = _parse(resp.text)
        raw, attempts = resp.text, 1
        if parsed is None and not (budget is not None and budget.exhausted()):
            try:
                resp2 = llm.complete(system, user + RETRY_NOTE, OUTPUT_JSON_SCHEMA)
                attempts = 2
                if budget is not None:
                    budget.charge(resp2.usage)
                if stats is not None:
                    stats.add_usage(resp2.usage)
                parsed, err2 = _parse(resp2.text)
                raw = resp.text + "\n---retry---\n" + resp2.text
                err = None if parsed is not None else f"{err} | retry: {err2}"
                usage = {k: usage.get(k, 0) + resp2.usage.get(k, 0) for k in set(usage) | set(resp2.usage)}
                resp = resp2
            except Exception as e:  # noqa: BLE001
                err = f"{err} | retry failed: {e}"
        rec = PromptRecord(key=key, agent_id=spec.agent_id, model_id=spec.model_id, served_model=resp.model,
                           prompt_version=spec.prompt_version, snapshot_hash=snapshot.content_hash(), system=system,
                           user=user, response=raw, parsed=parsed, parse_error=err, attempts=attempts, usage=usage,
                           created_at=PromptCache.now())
        cache.put(rec)
    if rec.parsed is None:
        return _abstain(stats, snapshot, spec, "PARSE_ERROR", rec.parse_error or "")
    out = AgentOutput.model_validate(rec.parsed)
    if stats is not None:
        stats.signals += 1
    return AgentSignal(symbol=snapshot.symbol, as_of=pd.Timestamp(snapshot.as_of).date(), direction=out.direction,
                       conviction=out.conviction, horizon_days=out.horizon_days, thesis=out.thesis,
                       evidence=out.evidence, claims=out.claims, model_id=rec.served_model, prompt_hash=key,
                       trace_id=key[:16], agent_id=spec.agent_id)
