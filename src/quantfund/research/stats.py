"""Statistical inference for strategies (SPEC-03 §03.3; ML4T ch16, Hands-On ch7; Bailey & López de Prado).

Sharpe ratios are *per period* inside these formulas; annualise only for display.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(r, periods: int = 252, rf: float = 0.0) -> float:
    """Arithmetic annualisation: mean(r - rf)/std(r) * sqrt(P), ddof=1."""
    x = np.asarray(pd.Series(r).dropna(), float) - rf / periods
    if len(x) < 2 or x.std(ddof=1) == 0:
        return np.nan
    return float(x.mean() / x.std(ddof=1) * np.sqrt(periods))


def _moments(r):
    x = np.asarray(pd.Series(r).dropna(), float)
    sr = x.mean() / x.std(ddof=1)
    return x, sr, float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))


def sharpe_se(sr: float, T: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    return float(np.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr**2) / (T - 1)))


def probabilistic_sharpe(r, sr_benchmark: float = 0.0) -> float:
    """P(true SR > SR*) given sample SR, skew, kurtosis (per-period SR*)."""
    x, sr, g3, g4 = _moments(r)
    den = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(len(x) - 1) / den))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum per-period SR among n_trials zero-skill strategies with SR variance var_sr."""
    if n_trials <= 1:
        return 0.0
    n = n_trials
    z1 = stats.norm.ppf(1 - 1 / n)
    z2 = stats.norm.ppf(1 - 1 / (n * np.e))
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(r, n_trials: int, var_sr_trials: float | None = None) -> float:
    """DSR = PSR evaluated at the expected max SR of n_trials (per-period variance of trial SRs).

    If the variance of trial Sharpes is unknown we use the sampling variance of SR under the null, 1/(T-1).
    """
    x = np.asarray(pd.Series(r).dropna(), float)
    v = var_sr_trials if var_sr_trials is not None else 1.0 / (len(x) - 1)
    return probabilistic_sharpe(x, expected_max_sharpe(n_trials, v))


def min_track_record_length(r, sr_benchmark: float = 0.0, alpha: float = 0.05) -> float:
    """Number of periods needed for PSR(SR*) >= 1 - alpha."""
    _, sr, g3, g4 = _moments(r)
    if sr <= sr_benchmark:
        return np.inf
    z = stats.norm.ppf(1 - alpha)
    return float(1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (z / (sr - sr_benchmark)) ** 2)


def newey_west_tstat(x: np.ndarray, lags: int = 1) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()  # leaklint: allow QL007 residuals of the series being tested
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def paired_ttest(r_a, r_b) -> dict:
    a, b = pd.Series(r_a).align(pd.Series(r_b), join="inner")
    d = (a - b).dropna()
    t, p = stats.ttest_1samp(d, 0.0)
    return {"t": float(t), "p": float(p), "mean_diff": float(d.mean())}


def _stationary_bootstrap_idx(n: int, block: float, rng) -> np.ndarray:
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    p = 1.0 / block
    for i in range(1, n):
        idx[i] = rng.integers(n) if rng.random() < p else (idx[i - 1] + 1) % n
    return idx


def sharpe_diff_bootstrap(r_a, r_b, n_boot: int = 2000, block: float | None = None, seed: int = 0,
                          periods: int = 252, ci: float = 0.95) -> dict:
    a, b = pd.Series(r_a).align(pd.Series(r_b), join="inner")
    m = a.notna() & b.notna()
    A, B = a[m].to_numpy(), b[m].to_numpy()
    n = len(A)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        idx = _stationary_bootstrap_idx(n, block, rng) if block else rng.integers(0, n, n)
        diffs[k] = sharpe(A[idx], periods) - sharpe(B[idx], periods)
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"diff": sharpe(A, periods) - sharpe(B, periods), "lo": float(lo), "hi": float(hi),
            "p_le_0": float((diffs <= 0).mean())}


def holm(pvalues, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    reject = np.zeros(m, bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject


def benjamini_hochberg(pvalues, q: float = 0.10) -> np.ndarray:
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    thresh = q * np.arange(1, m + 1) / m
    passed = p[order] <= thresh
    reject = np.zeros(m, bool)
    if passed.any():
        kmax = np.max(np.where(passed)[0])
        reject[order[: kmax + 1]] = True
    return reject
