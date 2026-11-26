"""Hierarchical allocation v2: Marchenko-Pastur denoising, gap-statistic cluster count, NCO, HERC
(SPEC-12 §12.5; López de Prado 2019/2020, Raffinot 2018; Riskfolio-Lib as oracle only).

First principle — solve small, well-conditioned problems. A covariance estimated from T ≈ 3N observations has
eigenvalues spread by noise (Marchenko-Pastur); inverting it amplifies the smallest, noisiest ones. NCO optimises
inside clusters, then across clusters, so one near-singular block cannot blow up the whole solution.
A DETONED matrix (market mode removed) is used only to find clusters, never inverted.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from quantfund.portfolio.optim import AllocContext


def _corr(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd), sd


def denoise_mp(cov: pd.DataFrame, q: float, detone: bool = False, n_market: int = 1) -> pd.DataFrame:
    """Constant-residual-eigenvalue denoising: eigenvalues of the correlation matrix below the Marchenko-Pastur
    edge λ+ = (1 + 1/√q)² (q = T/N) are replaced by their average, which preserves the trace; the result is
    rescaled to a unit diagonal and mapped back to covariance with the original volatilities (diagonal kept).
    ``detone`` additionally removes the top ``n_market`` modes — for clustering only (singular by design)."""
    C, sd = _corr(cov.to_numpy())
    ev, V = np.linalg.eigh(C)
    lam_plus = (1 + np.sqrt(1 / q)) ** 2
    noise = ev < lam_plus
    if noise.sum() >= 1 and noise.sum() < len(ev):
        ev = ev.copy()
        ev[noise] = ev[noise].mean()
    C2 = (V * ev) @ V.T
    if detone:
        top = np.argsort(ev)[::-1][:n_market]
        C2 = C2 - (V[:, top] * ev[top]) @ V[:, top].T
    d = np.sqrt(np.clip(np.diag(C2), 1e-300, None))
    C2 = C2 / np.outer(d, d)
    np.fill_diagonal(C2, 1.0)
    return pd.DataFrame(C2 * np.outer(sd, sd), index=cov.index, columns=cov.columns)


def corr_distance(cov: pd.DataFrame, codependence: Literal["pearson", "spearman"] = "pearson",
                  returns: pd.DataFrame | None = None) -> np.ndarray:
    if codependence == "spearman" and returns is not None:
        C = returns.rank().corr().to_numpy()
    else:
        C, _ = _corr(cov.to_numpy())
    return np.sqrt(np.clip(0.5 * (1 - C), 0, None))


def _clusters(dist: np.ndarray, k: int, method: str = "ward") -> np.ndarray:
    if k <= 1 or len(dist) <= 1:
        return np.ones(len(dist), dtype=int)
    Z = linkage(squareform(dist, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust")


def _log_wk(dist: np.ndarray, labels: np.ndarray) -> float:
    w = 0.0
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) > 1:
            w += (dist[np.ix_(idx, idx)] ** 2).sum() / (2 * len(idx))
    return float(np.log(max(w, 1e-300)))


def gap_statistic_k(dist: np.ndarray, max_k: int, n_ref: int = 20, seed: int = 0, method: str = "ward") -> int:
    """Tibshirani-Walther-Hastie gap statistic on a distance matrix: reference sets are drawn uniformly in the
    bounding box of a classical-MDS embedding. The smallest k with Gap(k) ≥ Gap(k+1) − s_{k+1}. Fixed rule,
    not tuned (SPEC-12 §12.5)."""
    n = len(dist)
    max_k = max(1, min(max_k, n - 1))
    J = np.eye(n) - 1 / n
    Bm = -0.5 * J @ (dist**2) @ J
    ev, V = np.linalg.eigh(Bm)
    keep = ev > 1e-12
    X = V[:, keep] * np.sqrt(ev[keep])
    rng = np.random.default_rng(seed)
    lo, hi = X.min(0), X.max(0)
    gaps, sks = [], []
    for k in range(1, max_k + 2):
        wk = _log_wk(dist, _clusters(dist, k, method))
        ref = []
        for _ in range(n_ref):
            Xr = rng.uniform(lo, hi, size=X.shape)
            dr = np.sqrt(((Xr[:, None, :] - Xr[None, :, :]) ** 2).sum(-1))
            ref.append(_log_wk(dr, _clusters(dr, k, method)))
        ref = np.array(ref)
        gaps.append(ref.mean() - wk)
        sks.append(ref.std() * np.sqrt(1 + 1 / n_ref))
    for k in range(1, max_k + 1):
        if gaps[k - 1] >= gaps[k] - sks[k]:
            return k
    return max_k


def _mv_closed(S: np.ndarray) -> np.ndarray:
    """Unconstrained minimum-variance weights Σ⁻¹1 / 1ᵀΣ⁻¹1."""
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def _inner(S: np.ndarray, how: str) -> np.ndarray:
    if how == "min_variance":
        return _mv_closed(S)
    if how == "inverse_variance":
        iv = 1 / np.diag(S)
        return iv / iv.sum()
    if how == "equal_weight":
        return np.full(len(S), 1 / len(S))
    raise ValueError(how)


def nco(ctx: AllocContext, inner: str = "min_variance", outer: str = "min_variance", k: int | None = None,
        linkage_method: str = "ward", codependence: Literal["pearson", "spearman"] = "pearson",
        denoise_q: float | None = None) -> pd.Series:
    """Nested Clustered Optimisation: cluster (on the detoned, denoised correlation if q is given), optimise inside
    each cluster, collapse each cluster to one synthetic asset with covariance wᵀΣw, optimise across clusters,
    multiply. On a block-diagonal Σ this equals the global optimum exactly (AC-12.5.1)."""
    cov = ctx.cov
    S = cov.to_numpy()
    clus_cov = denoise_mp(cov, denoise_q, detone=True) if denoise_q else cov
    dist = corr_distance(clus_cov, codependence, ctx.returns)
    k = k or gap_statistic_k(dist, max_k=min(10, len(S) - 1), method=linkage_method)
    labels = _clusters(dist, k, linkage_method)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    W = np.zeros((len(S), len(groups)))
    for j, g in enumerate(groups):
        W[g, j] = _inner(S[np.ix_(g, g)], inner)
    S_red = W.T @ S @ W
    w_out = _inner(S_red, outer)
    return pd.Series(W @ w_out, index=cov.index)


def herc(ctx: AllocContext, rm: str = "mv", k: int | None = None, linkage_method: str = "ward") -> pd.Series:
    """Hierarchical Equal Risk Contribution (Raffinot): split risk top-down along the dendrogram between sibling
    clusters in inverse proportion to their risk, stopping at k clusters (gap statistic); equal risk inside."""
    from scipy.cluster.hierarchy import to_tree

    from quantfund.portfolio.optim import risk_and_grad

    cov = ctx.cov
    S = cov.to_numpy()
    dist = corr_distance(cov)
    k = k or gap_statistic_k(dist, max_k=min(10, len(S) - 1), method=linkage_method)
    if len(S) == 1:
        return pd.Series(1.0, index=cov.index)
    labels = _clusters(dist, k, linkage_method)

    def cluster_risk(idx):
        iv = 1 / np.diag(S)[idx]
        w = np.zeros(len(S))
        w[idx] = iv / iv.sum()
        if rm == "mv":
            return float(w @ S @ w)
        return risk_and_grad(w, ctx, rm, 0.05)[0]

    root = to_tree(linkage(squareform(dist, checks=False), method=linkage_method))
    alloc = np.ones(len(S))

    def leaves(node):
        return np.array(node.pre_order())

    def recurse(node):
        idx = leaves(node)
        if len(np.unique(labels[idx])) <= 1 or node.is_leaf():
            iv = 1 / np.diag(S)[idx]  # equal risk inside a final cluster (naive risk parity)
            alloc[idx] *= iv / iv.sum()
            return
        a, b = leaves(node.get_left()), leaves(node.get_right())
        ra, rb = cluster_risk(a), cluster_risk(b)
        alpha = rb / (ra + rb)
        alloc[a] *= alpha
        alloc[b] *= 1 - alpha
        recurse(node.get_left())
        recurse(node.get_right())

    recurse(root)
    return pd.Series(alloc / alloc.sum(), index=cov.index)
