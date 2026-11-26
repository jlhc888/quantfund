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
    x = np.asarray(pd.Series(r).dropna())
    var = -np.quantile(x, 1 - alpha)
    tail = x[x <= -var]
    return float(-tail.mean()) if len(tail) else var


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
