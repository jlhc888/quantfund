"""Population Stability Index (SPEC-05 §05.10; ML4T ch19, ch26).

< 0.10 minimal shift · 0.10-0.25 investigate · > 0.25 significant (retrain only if performance also decays).
"""

from __future__ import annotations

import numpy as np


def psi(expected, actual, bins: int = 10, eps: float = 1e-6) -> float:
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e, a = e[np.isfinite(e)], a[np.isfinite(a)]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.maximum(pe, eps), np.maximum(pa, eps)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_level(value: float) -> str:
    return "none" if value < 0.10 else ("investigate" if value <= 0.25 else "significant")
