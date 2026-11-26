"""Prompt cache = audit record (SPEC-13 §13.2). Hash-chained, append-only JSONL.

Key = sha256(agent_id, model_id, prompt_version, system, user). The cache is the source of truth for
backtests: a replay reads the recorded answer instead of re-asking a non-deterministic model, so replays never
drift; and every answer — including unparseable ones — is kept with its prompt, usage and cost.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from quantfund.core.persist import Journal


def prompt_key(agent_id: str, model_id: str, prompt_version: str, system: str, user: str) -> str:
    blob = json.dumps([agent_id, model_id, prompt_version, system, user], ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class PromptRecord(BaseModel):
    key: str
    agent_id: str
    model_id: str  # requested
    served_model: str  # actually answered (may differ after a refusal fallback)
    prompt_version: str
    snapshot_hash: str
    system: str
    user: str
    response: str
    parsed: dict | None = None
    parse_error: str | None = None
    attempts: int = 1
    usage: dict = {}
    created_at: datetime


class PromptCache:
    def __init__(self, path: str | Path | None = None):
        self.journal = Journal(path) if path is not None else None
        self._mem: dict[str, PromptRecord] = {}
        if self.journal is not None:
            for e in self.journal.events("prompt_record"):
                r = PromptRecord.model_validate(e["payload"]["record"])
                self._mem[r.key] = r

    def get(self, key: str) -> PromptRecord | None:
        return self._mem.get(key)

    def put(self, rec: PromptRecord) -> None:
        if rec.key in self._mem:
            return  # first answer wins: the cache never rewrites history
        self._mem[rec.key] = rec
        if self.journal is not None:
            self.journal.append("prompt_record", record=json.loads(rec.model_dump_json()))

    def __len__(self) -> int:
        return len(self._mem)

    @staticmethod
    def now() -> datetime:
        return datetime.now(UTC)
