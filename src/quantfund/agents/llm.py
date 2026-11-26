"""LLM clients (SPEC-13 §13.2, §13.9). The agent layer depends only on the ``LLMClient`` protocol.

* ``AnthropicLLM`` — Claude through the official ``anthropic`` SDK (optional dependency: ``uv add anthropic``),
  JSON-schema constrained output, explicit effort, server-side refusal fallbacks. The model that ACTUALLY served
  the request (``response.model``) is recorded: after a fallback it can differ from the one requested, and the
  contamination rule applies to the model that answered.
* ``MockLLM`` — deterministic, offline, counts calls (tests, replays, synthetic studies).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

# $ per million tokens (input, output) — first-party list prices; update when pricing changes
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: dict = field(default_factory=dict)  # input_tokens, output_tokens, cost_usd, latency_ms
    stop_reason: str = "end_turn"


class LLMClient(Protocol):
    model_id: str

    def complete(self, system: str, user: str, schema: dict) -> LLMResponse: ...


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * pin + output_tokens * pout) / 1e6


class AnthropicLLM:
    def __init__(self, model_id: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000,
                 fallbacks: bool = True, client=None):
        self.model_id, self.effort, self.max_tokens, self.fallbacks = model_id, effort, max_tokens, fallbacks
        self._client = client

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - optional dependency
                raise LLMError("install the Anthropic SDK: uv add anthropic") from e
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, user: str, schema: dict) -> LLMResponse:  # pragma: no cover - network
        client = self._get_client()
        kwargs = dict(model=self.model_id, max_tokens=self.max_tokens, system=system,
                      messages=[{"role": "user", "content": user}],
                      output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}})
        t0 = time.monotonic()
        if self.fallbacks:
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            cat = getattr(getattr(resp, "stop_details", None), "category", None)
            raise LLMError(f"refused ({cat})")
        text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cost_usd": cost_usd(resp.model, u.input_tokens, u.output_tokens),
                 "latency_ms": int((time.monotonic() - t0) * 1000)}
        return LLMResponse(text=text, model=resp.model, usage=usage, stop_reason=resp.stop_reason)


class MockLLM:
    """Deterministic offline model: ``responder(system, user) -> dict | str``. Counts every call."""

    def __init__(self, responder: Callable[[str, str], dict | str], model_id: str = "mock-model",
                 cost_per_call: float = 0.0):
        self.responder, self.model_id, self.cost_per_call = responder, model_id, cost_per_call
        self.calls = 0

    def complete(self, system: str, user: str, schema: dict) -> LLMResponse:
        self.calls += 1
        out = self.responder(system, user)
        text = out if isinstance(out, str) else json.dumps(out)
        return LLMResponse(text=text, model=self.model_id,
                           usage={"input_tokens": len(system + user) // 4, "output_tokens": len(text) // 4,
                                  "cost_usd": self.cost_per_call, "latency_ms": 0})
