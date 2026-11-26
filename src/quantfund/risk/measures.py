"""Risk measures (SPEC-05 §05.6; ML4T ch19, Hands-On ch7). Drawdown is the quantity that ends funds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def equity_curve(r: pd.Series, start: float = 1.0) -> pd.Series:
    return start * (1 + r.fillna(0)).cumprod()


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown_series(equity_curve(r)).min())


def max_drawdown_duration(r: pd.Series) -> int:
    dd = drawdown_series(equity_curve(r))
    under = dd < 0
    runs = under.astype(int).groupby((~under).cumsum()).cumsum()
    return int(runs.max()) if len(runs) else 0


def drawdown_table(r: pd.Series, top: int = 5) -> pd.DataFrame:
    eq = equity_curve(r)
    dd = drawdown_series(eq)
    rows, i, idx = [], 0, dd.index
    vals = dd.to_numpy()
    while i < len(vals):
        if vals[i] < 0:
            start = i - 1 if i > 0 else 0
            j = i
            while j < len(vals) and vals[j] < 0:
                j += 1
            trough = i + int(np.argmin(vals[i:j]))
            rows.append({
                "peak": idx[start], "trough": idx[trough], "recovery": idx[j] if j < len(vals) else pd.NaT,
                "depth": float(vals[trough]), "duration": j - start,
            })
            i = j
        else:
            i += 1
    out = pd.DataFrame(rows, columns=["peak", "trough", "recovery", "depth", "duration"])
    return out.sort_values("depth").head(top).reset_index(drop=True)


def ulcer_index(r: pd.Series) -> float:
    dd = drawdown_series(equity_curve(r))
    return float(np.sqrt((dd**2).mean()))


def historical_var(r: pd.Series, alpha: float = 0.95) -> float:
    return float(-np.nanquantile(r, 1 - alpha))


def historical_cvar(r: pd.Series, alpha: float = 0.95) -> float:
    """Expected loss in the worst (1 − alpha) share of outcomes, Rockafellar-Uryasev style: exactly (1 − alpha)·T
    observations' worth of mass, with a fractional boundary observation. (The earlier "mean of all x ≤ VaR"
    over-counted tied observations at the boundary — ties are generic at a CVaR-optimal portfolio.)"""
    x = np.asarray(pd.Series(r).dropna(), float)
    return cvar_ru(x, 1 - alpha)


def parametric_var(r: pd.Series, alpha: float = 0.95) -> float:
    x = pd.Series(r).dropna()
    return float(-(x.mean() + stats.norm.ppf(1 - alpha) * x.std()))


def cornish_fisher_var(r: pd.Series, alpha: float = 0.95) -> float:
    x = pd.Series(r).dropna()
    z = stats.norm.ppf(1 - alpha)
    s, k = stats.skew(x), stats.kurtosis(x)  # excess kurtosis
    zc = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return float(-(x.mean() + zc * x.std()))


def kupiec_pof(exceptions: int, n: int, alpha: float = 0.95) -> dict:
    """Kupiec proportion-of-failures LR test for VaR backtesting."""
    p = 1 - alpha
    x = exceptions
    phat = x / n if n else 0
    def ll(q):
        q = min(max(q, 1e-12), 1 - 1e-12)
        return (n - x) * np.log(1 - q) + x * np.log(q)
    lr = -2 * (ll(p) - ll(phat))
    return {"lr": float(lr), "p_value": float(1 - stats.chi2.cdf(lr, 1)), "ratio": phat / p if p else np.nan}


# ---------------------------------------------------------------- tail measures (SPEC-12 §12.2), alpha = tail prob
def var_tail(r, alpha: float = 0.05) -> float:
    """Historical VaR at tail probability alpha (loss, positive number)."""
    return float(-np.quantile(np.asarray(r, float), alpha))


def cvar_ru(r, alpha: float = 0.05) -> float:
    """Rockafellar-Uryasev CVaR: min_ζ ζ + E[(L − ζ)⁺]/α with L = −r; exactly the LP objective of ``min_cvar``.
    Equals the mean of the worst αT losses when αT is an integer."""
    L = -np.asarray(r, float)
    T = len(L)
    k = alpha * T
    s = np.sort(L)[::-1]
    n = int(np.floor(k))
    tot = s[:n].sum() + (k - n) * (s[n] if n < T else 0.0)
    return float(tot / k)


def _dd_path(r, compounded: bool) -> np.ndarray:
    x = np.asarray(r, float)
    if compounded:
        eq = np.cumprod(1 + x)
        eq = np.r_[1.0, eq]
        return 1 - eq / np.maximum.accumulate(eq)
    c = np.r_[0.0, np.cumsum(x)]
    return np.maximum.accumulate(c) - c


def cdar(r, alpha: float = 0.05, compounded: bool = False) -> float:
    """Conditional drawdown at risk: CVaR (RU) of the drawdown path. Uncompounded by default (the LP's measure);
    report realised performance with compounded=True."""
    d = _dd_path(r, compounded)[1:]
    return cvar_ru(-d, alpha)


def evar(r, alpha: float = 0.05) -> float:
    """Entropic VaR: inf_{z>0} z·log(mean(exp(−r/z))/α). Upper-bounds CVaR (Ahmadi-Javid 2012)."""
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    x = np.asarray(r, float)
    T = len(x)

    def f(logz):
        z = np.exp(logz)
        return z * (logsumexp(-x / z) - np.log(T) - np.log(alpha))

    scale = max(np.std(x), 1e-12)
    res = minimize_scalar(f, bounds=(np.log(scale) - 12, np.log(scale) + 12), method="bounded",
                          options={"xatol": 1e-10})
    return float(min(res.fun, f(np.log(scale) + 12)))
