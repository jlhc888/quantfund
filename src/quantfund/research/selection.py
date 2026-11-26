"""Selection-bias suite (SPEC-11 §11.4; ML4T 3e `uncertainty.py`/`cohort_metrics.py`, Bailey et al., White 2000,
Hansen 2005).

Why: the best of N zero-skill trials has Sharpe ≈ σ·sqrt(2 ln N). Deflation must count INDEPENDENT trials:
20 ridge alphas are ~2 effective trials (raw K over-penalises), unrelated families pooled are under-counted.
PBO measures directly how often the in-sample winner lands below the out-of-sample median.
"""

from __future__ import annotations

from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from quantfund.research.stats import _stationary_bootstrap_idx, deflated_sharpe, probabilistic_sharpe


def effective_trials(R: pd.DataFrame, method: Literal["eigen_entropy", "marchenko_pastur"] = "eigen_entropy") -> float:
    """Effective number of independent trials from the correlation spectrum of trial return series (T × K)."""
    X = R.dropna(how="any")
    K = X.shape[1]
    if K <= 1:
        return float(K)
    sd = X.std()
    X = X.loc[:, sd > 0]
    if X.shape[1] <= 1:
        return 1.0
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(X.to_numpy(), rowvar=False)), 0, None)
    if method == "marchenko_pastur":
        lam_plus = (1 + np.sqrt(X.shape[1] / len(X))) ** 2
        return float(max(1, int((lam > lam_plus).sum())))
    p = lam / lam.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def sharpe_se(r, autocorr: bool = True) -> float:
    """Per-period Sharpe standard error (Mertens 2002) with an AR(1) inflation (1+ρ1)/(1-ρ1) of the mean's variance."""
    x = np.asarray(pd.Series(r).dropna(), float)
    T = len(x)
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    var = (1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (T - 1)
    if autocorr and T > 3:
        rho = float(np.corrcoef(x[1:], x[:-1])[0, 1])
        rho = float(np.clip(rho, -0.95, 0.95))
        var *= (1 + rho) / (1 - rho)
    return float(np.sqrt(max(var, 0.0)))


def pbo_cscv(perf: pd.DataFrame, n_splits: int = 16, max_combinations: int = 2000, seed: int = 0) -> dict:
    """Probability of Backtest Overfitting via combinatorially symmetric cross-validation (Bailey et al. 2017).

    ``perf``: T × N matrix of per-period returns, one column per trial. Rows are split into S contiguous blocks;
    every choice of S/2 blocks is in-sample, the complement out-of-sample. For the IS-best trial n*, its OOS
    relative rank ω gives logit λ = ln(ω/(1-ω)); PBO = P(λ ≤ 0).
    """
    X = perf.dropna(how="any").to_numpy(float)
    T, N = X.shape
    S = n_splits - (n_splits % 2)
    blocks = np.array_split(np.arange(T), S)
    n = np.array([len(b) for b in blocks], float)[:, None]
    s1 = np.stack([X[b].sum(0) for b in blocks])
    s2 = np.stack([(X[b] ** 2).sum(0) for b in blocks])
    combos = list(combinations(range(S), S // 2))
    rng = np.random.default_rng(seed)
    if len(combos) > max_combinations:
        combos = [combos[i] for i in rng.choice(len(combos), max_combinations, replace=False)]

    def sr(idx):
        cnt, a, b = n[idx].sum(), s1[idx].sum(0), s2[idx].sum(0)
        mu = a / cnt
        var = np.maximum(b / cnt - mu**2, 1e-18)
        return mu / np.sqrt(var)

    lam, is_best, oos_best = [], [], []
    allb = set(range(S))
    for c in combos:
        ins, oos = list(c), sorted(allb - set(c))
        sr_is, sr_oos = sr(ins), sr(oos)
        k = int(np.argmax(sr_is))
        omega = (stats.rankdata(sr_oos)[k]) / (N + 1)
        lam.append(np.log(omega / (1 - omega)))
        is_best.append(sr_is[k])
        oos_best.append(sr_oos[k])
    lam = np.array(lam)
    slope = float(np.polyfit(is_best, oos_best, 1)[0]) if len(set(np.round(is_best, 12))) > 1 else np.nan
    return {"pbo": float((lam <= 0).mean()), "logit_median": float(np.median(lam)),
            "degradation_slope": slope, "n_combinations": len(combos), "n_trials": N}


def _boot_means(D: np.ndarray, block: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    T = len(D)
    return np.stack([D[_stationary_bootstrap_idx(T, block, rng)].mean(0) for _ in range(n_boot)])


def whites_reality_check(R: pd.DataFrame, r_bench: pd.Series, block: int = 10, n_boot: int = 2000, seed: int = 0) -> dict:
    """H0: no trial beats the benchmark. Stationary bootstrap preserves time and cross-trial dependence."""
    Rb = R.join(r_bench.rename("__b"), how="inner").dropna()
    D = (Rb.drop(columns="__b").to_numpy() - Rb["__b"].to_numpy()[:, None])
    T = len(D)
    dbar = D.mean(0)
    V = np.sqrt(T) * dbar.max()
    boot = _boot_means(D, block, n_boot, seed)
    Vb = np.sqrt(T) * (boot - dbar).max(axis=1)
    return {"stat": float(V), "p_value": float((Vb >= V).mean()), "best": str(R.columns[int(np.argmax(dbar))])}


def hansen_spa(R: pd.DataFrame, r_bench: pd.Series, block: int = 10, n_boot: int = 2000, seed: int = 0) -> dict:
    """Hansen's SPA (consistent version): studentised, with poor models' means recentred so they don't dilute power."""
    Rb = R.join(r_bench.rename("__b"), how="inner").dropna()
    D = (Rb.drop(columns="__b").to_numpy() - Rb["__b"].to_numpy()[:, None])
    T = len(D)
    dbar = D.mean(0)
    boot = _boot_means(D, block, n_boot, seed)
    omega = np.maximum(np.sqrt(T) * boot.std(0), 1e-12)
    stat = max(float((np.sqrt(T) * dbar / omega).max()), 0.0)
    thresh = -np.sqrt(omega**2 / T * 2 * np.log(np.log(max(T, 3))))
    mu_c = np.where(dbar >= thresh, dbar, 0.0)
    Z = np.sqrt(T) * (boot - mu_c) / omega
    Zmax = np.maximum(Z.max(axis=1), 0.0)
    return {"stat": stat, "p_value": float((Zmax >= stat).mean())}


def cohort_metrics(R: pd.DataFrame, r_bench: pd.Series | None = None, n_splits: int = 16, seed: int = 0) -> dict:
    """Everything G3 needs for a family of trials (T × K OOS returns)."""
    X = R.dropna(how="all").fillna(0.0)
    sr = X.mean() / X.std(ddof=1)
    best = str(sr.idxmax())
    var_sr = float(sr.var(ddof=1)) if len(sr) > 1 else None
    raw_k, er_k, mp_k = float(X.shape[1]), effective_trials(X), effective_trials(X, "marchenko_pastur")
    out = {
        "best_trial": best, "raw_k": raw_k, "er_k": er_k, "mp_k": mp_k,
        "psr_best": probabilistic_sharpe(X[best]),
        "dsr_raw_k": deflated_sharpe(X[best], raw_k, var_sr),
        "dsr_er_k": deflated_sharpe(X[best], er_k, var_sr),
    }
    if X.shape[1] >= 2:
        out.update({f"pbo_{k}": v for k, v in pbo_cscv(X, n_splits=n_splits, seed=seed).items()})
    bench = r_bench if r_bench is not None else pd.Series(0.0, index=X.index)
    out["reality_check_p"] = whites_reality_check(X, bench, seed=seed, n_boot=1000)["p_value"]
    return out
