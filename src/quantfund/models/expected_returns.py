"""Black-Litterman bridge from scores to expected returns (SPEC-12 §12.6; Grinold-Kahn, He-Litterman).

First principle — expected returns are the noisiest input. Shrink them toward a zero-alpha prior (the
equilibrium Π = δΣw_eq) in proportion to MEASURED skill: Grinold's α_i = IC · σ_i · z_i, with view uncertainty
from the IC's standard error. The IC must come from PRIOR folds only; in-sample IC is look-ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def views_from_scores(scores: pd.Series, ic: float, vol: pd.Series, ic_se: float | None = None,
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One absolute view per scored name: P = I, Q_i = IC·σ_i·z_i, Ω_ii = (σ_i·z_i·se(IC))² (or (σ_i·|IC|)² when
    no standard error is given: a view no more certain than the skill that produced it)."""
    s = scores.dropna()
    z = (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0.0  # leaklint: allow QL007 one cross-section
    sig = vol.reindex(s.index).to_numpy(float)
    P = np.eye(len(s))
    Q = ic * sig * z.to_numpy()
    unc = (sig * np.abs(z.to_numpy()) * ic_se) if ic_se is not None else sig * abs(ic)
    Omega = np.diag(np.maximum(unc, 1e-12) ** 2)
    return P, Q, Omega


def black_litterman(cov: pd.DataFrame, w_eq: pd.Series, P: np.ndarray | None = None, Q: np.ndarray | None = None,
                    Omega: np.ndarray | None = None, delta: float = 2.5, tau: float | None = None,
                    ) -> tuple[pd.Series, pd.DataFrame]:
    """Posterior mean and covariance. Uses the form μ = Π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(Q − PΠ), which stays exact as
    Ω → 0 (views binding: Pμ = Q). Ω defaults to He-Litterman diag(PτΣPᵀ). Posterior covariance Σ + M,
    M = τΣ − τΣPᵀ(PτΣPᵀ+Ω)⁻¹PτΣ ⪰ 0."""
    names = cov.index
    S = cov.to_numpy()
    tau = 0.05 if tau is None else tau
    pi = delta * S @ w_eq.reindex(names).fillna(0.0).to_numpy()
    if P is None or len(P) == 0:
        return pd.Series(pi, index=names), pd.DataFrame(S + tau * S, index=names, columns=names)
    tS = tau * S
    Om = np.diag(np.diag(P @ tS @ P.T)) if Omega is None else Omega
    K = tS @ P.T @ np.linalg.pinv(P @ tS @ P.T + Om)
    mu = pi + K @ (Q - P @ pi)
    M = tS - K @ P @ tS
    M = (M + M.T) / 2
    return pd.Series(mu, index=names), pd.DataFrame(S + M, index=names, columns=names)
