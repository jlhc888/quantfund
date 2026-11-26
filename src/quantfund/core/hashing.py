"""Deterministic hashing for configs, data and order ids (reproducibility, ML4T ch26 run manifests)."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd


def _default(o: Any) -> Any:
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if hasattr(o, "model_dump"):
        return o.model_dump()
    if hasattr(o, "isoformat"):
        return o.isoformat()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def stable_hash(obj: Any, length: int = 16) -> str:
    """SHA-256 of a canonical JSON encoding (sorted keys)."""
    payload = json.dumps(obj, sort_keys=True, default=_default, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:length]


def frame_hash(df: pd.DataFrame, length: int = 16) -> str:
    """Content hash of a DataFrame (index + values)."""
    h = pd.util.hash_pandas_object(df, index=True).values
    return hashlib.sha256(h.tobytes()).hexdigest()[:length]
