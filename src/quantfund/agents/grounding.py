"""Numeric grounding (SPEC-13 §13.7): every number an agent relies on must exist in its snapshot.

Declared claims ({metric, value}) must match the snapshot within 1% relative (or an absolute floor); a
mismatch or an unknown metric rejects the signal (``UNGROUNDED_NUMBER``). Numbers in the free-text thesis
that match no snapshot value are warnings — confabulated figures are the classic failure mode.
"""

from __future__ import annotations

import math
import re

NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?%?")


def _close(a: float, b: float, rel: float, floor: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(rel * abs(b), floor)


def check_claims(claims, facts: dict[str, float], rel: float = 0.01, floor: float = 1e-4) -> list[str]:
    """Rejection details (empty = grounded). Percent claims may be given as 12 or 0.12 for a 0.12 fact."""
    out = []
    for c in claims:
        metric, value = (c.metric, c.value) if hasattr(c, "metric") else (c["metric"], c["value"])
        if metric not in facts:
            out.append(f"unknown metric {metric!r}")
            continue
        f = facts[metric]
        if not (_close(value, f, rel, floor) or _close(value / 100.0, f, rel, floor)):
            out.append(f"{metric}: claimed {value:g}, snapshot {f:.6g}")
    return out


def undeclared_numbers(thesis: str, facts: dict[str, float], rel: float = 0.01, floor: float = 1e-4) -> list[str]:
    """Numbers in the thesis text that match no snapshot value (as given, or as a percentage)."""
    vals = [v for v in facts.values() if v is not None and math.isfinite(v)]
    warn = []
    for tok in NUM_RE.findall(thesis):
        pct = tok.endswith("%")
        x = float(tok.rstrip("%"))
        cands = [x / 100.0] if pct else [x, x / 100.0]
        if not any(_close(c, v, rel, floor) for c in cands for v in vals):
            warn.append(tok)
    return warn
