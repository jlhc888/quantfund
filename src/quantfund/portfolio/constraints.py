"""Portfolio constraints (SPEC-05 §05.5). Applied in a fixed order; output always satisfies all of them."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _cap_side(w: pd.Series, cap: float) -> pd.Series:
    """Cap |w| at cap, redistributing excess pro rata to uncapped names on the same side (iterative)."""
    w = w.copy()
    total = w.sum()
    for _ in range(100):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w > 0) & (w < cap)
        if not free.any() or excess <= 0:
            break
        w[free] += excess * w[free] / w[free].sum()
    # if capacity insufficient, total shrinks — that is the conservative outcome
    return w.clip(upper=cap) if total > 0 else w


def apply_constraints(
    w: pd.Series,
    max_weight: float = 0.10,
    max_gross: float = 1.5,
    net_min: float = -1.0,
    net_max: float = 1.0,
    min_weight: float = 1e-4,
) -> tuple[pd.Series, list[str]]:
    binding: list[str] = []
    w = w.fillna(0.0).astype(float)
    longs, shorts = w.clip(lower=0), (-w).clip(lower=0)
    if (longs > max_weight + 1e-12).any() or (shorts > max_weight + 1e-12).any():
        binding.append("max_weight")
        longs, shorts = _cap_side(longs, max_weight), _cap_side(shorts, max_weight)
    w = longs - shorts
    small = (w.abs() < min_weight) & (w != 0)  # drop dust BEFORE gross/net so they stay satisfied
    if small.any():
        w[small] = 0.0
    gross = w.abs().sum()
    if gross > max_gross + 1e-12:
        binding.append("max_gross")
        w *= max_gross / gross
    net = w.sum()
    if net > net_max + 1e-12:
        binding.append("net_max")
        lg = w.clip(lower=0).sum()
        w[w > 0] *= max(lg - (net - net_max), 0) / lg if lg > 0 else 0
    elif net < net_min - 1e-12:
        binding.append("net_min")
        sg = -w.clip(upper=0).sum()
        w[w < 0] *= max(sg - (net_min - net), 0) / sg if sg > 0 else 0
    return w, binding


def check_constraints(w: pd.Series, max_weight, max_gross, net_min, net_max, tol: float = 1e-9) -> bool:
    return bool(
        (w.abs() <= max_weight + tol).all()
        and w.abs().sum() <= max_gross + tol
        and net_min - tol <= w.sum() <= net_max + tol
        and np.isfinite(w).all()
    )
