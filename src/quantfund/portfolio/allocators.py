"""Allocators (SPEC-05 §05.2; ML4T ch17, Bernut ch9).

Take a set of names and a covariance matrix, return non-negative weights summing to 1 (the sign/leg is
applied by the caller). Lesson from both books: equal weight and inverse vol are hard to beat; optimisers
mostly add estimation error; no allocator rescues a weak signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def _norm(w: pd.Series) -> pd.Series:
    w = w.clip(lower=0).fillna(0)
    s = w.sum()
    return w / s if s > 0 else pd.Series(1 / len(w), index=w.index)


def equal_weight(cov: pd.DataFrame, **_) -> pd.Series:
    return pd.Series(1 / len(cov), index=cov.index)


def inverse_vol(cov: pd.DataFrame, **_) -> pd.Series:
    return _norm(1 / np.sqrt(np.diag(cov)) * pd.Series(1.0, index=cov.index))


def risk_parity(cov: pd.DataFrame, tol: float = 1e-10, max_iter: int = 1000, **_) -> pd.Series:
    """Equal risk contribution via cyclical coordinate descent (Griveau-Billion et al.)."""
    S = cov.to_numpy()
    n = len(S)
    w = 1 / np.sqrt(np.diag(S))
    w /= w.sum()
    b = np.full(n, 1 / n)
    for _ in range(max_iter):
        w_old = w.copy()
        for i in range(n):
            a = S[i, i]
            c = S[i] @ w - a * w[i]
            sig = np.sqrt(w @ S @ w)
            w[i] = (-c + np.sqrt(c * c + 4 * a * b[i] * sig)) / (2 * a)
        if np.max(np.abs(w - w_old)) < tol:
            break
    return _norm(pd.Series(w, index=cov.index))


def risk_contributions(w: pd.Series, cov: pd.DataFrame) -> pd.Series:
    S = cov.loc[w.index, w.index].to_numpy()
    wv = w.to_numpy()
    sp = np.sqrt(wv @ S @ wv)
    return pd.Series(wv * (S @ wv) / sp, index=w.index)


def hrp(cov: pd.DataFrame, **_) -> pd.Series:
    """Hierarchical Risk Parity (López de Prado 2016)."""
    sd = np.sqrt(np.diag(cov))
    corr = cov.to_numpy() / np.outer(sd, sd)
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(dist, 0)
    if len(cov) == 1:
        return pd.Series(1.0, index=cov.index)
    order = leaves_list(linkage(squareform(dist, checks=False), method="single"))
    S = cov.to_numpy()
    w = np.ones(len(S))

    def cvar(items):
        sub = S[np.ix_(items, items)]
        iv = 1 / np.diag(sub)
        iv /= iv.sum()
        return iv @ sub @ iv

    clusters = [list(order)]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) <= 1:
                continue
            h = len(c) // 2
            a, b_ = c[:h], c[h:]
            va, vb = cvar(a), cvar(b_)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b_] *= 1 - alpha
            nxt += [a, b_]
        clusters = nxt
    return _norm(pd.Series(w, index=cov.index))


def _scaled(cov: pd.DataFrame) -> np.ndarray:
    """Covariance divided by its mean variance. Daily variances are ~1e-4, below SLSQP's default ftol (1e-6),
    which made the solver stop at its starting point (equal weight) — a SPEC-05 defect found in Phase 4."""
    S = cov.to_numpy()
    scale = float(np.mean(np.diag(S)))
    return S / scale if scale > 0 else S


def min_variance(cov: pd.DataFrame, max_weight: float = 1.0, **_) -> pd.Series:
    n = len(cov)
    max_weight = max(max_weight, 1 / n + 1e-9)  # keep the problem feasible
    S = _scaled(cov)
    res = minimize(lambda w: w @ S @ w, np.full(n, 1 / n), jac=lambda w: 2 * S @ w,
                   bounds=[(0, max_weight)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    return _norm(pd.Series(res.x, index=cov.index))


def mean_variance(cov: pd.DataFrame, mu: pd.Series | None = None, risk_aversion: float = 5.0,
                  max_weight: float = 1.0, **_) -> pd.Series:
    if mu is None:
        return min_variance(cov, max_weight=max_weight)
    n = len(cov)
    max_weight = max(max_weight, 1 / n + 1e-9)
    S, m = cov.to_numpy(), mu.reindex(cov.index).fillna(0).to_numpy()
    scale = float(np.mean(np.diag(S))) or 1.0  # same objective, rescaled so SLSQP's tolerances bite
    obj = lambda w: -(w @ m - 0.5 * risk_aversion * w @ S @ w) / scale
    res = minimize(obj, np.full(n, 1 / n), bounds=[(0, max_weight)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP",
                   options={"ftol": 1e-12, "maxiter": 500})
    return _norm(pd.Series(res.x, index=cov.index))


ALLOCATORS = {
    "equal_weight": equal_weight,
    "inverse_vol": inverse_vol,
    "risk_parity": risk_parity,
    "hrp": hrp,
    "min_variance": min_variance,
    "mean_variance": mean_variance,
}
