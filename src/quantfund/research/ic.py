"""Information-coefficient analysis (SPEC-03 §03.1; ML4T ch7, Cookbook ch10 / Alphalens).

IC_t = Spearman rank correlation, across assets, between the score known at t and the forward return.
Rules of thumb: mean IC 0.05 good, 0.10 excellent; IR ~ IC * sqrt(breadth).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.research.stats import newey_west_tstat


def ic_series(scores: pd.DataFrame, fwd: pd.DataFrame, method: str = "spearman", min_names: int = 5) -> pd.Series:
    s, f = scores.align(fwd, join="inner")
    valid = s.notna() & f.notna()
    if method == "spearman":
        s = s.where(valid).rank(axis=1)
        f = f.where(valid).rank(axis=1)
    else:
        s, f = s.where(valid), f.where(valid)
    sc = s.sub(s.mean(axis=1), axis=0)
    fc = f.sub(f.mean(axis=1), axis=0)
    num = (sc * fc).sum(axis=1)
    den = np.sqrt((sc**2).sum(axis=1) * (fc**2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    ic[valid.sum(axis=1) < min_names] = np.nan
    return ic.rename("ic")


def ic_summary(ic: pd.Series, horizon: int = 1) -> dict:
    x = ic.dropna()
    if len(x) < 3:
        return {"mean": np.nan, "std": np.nan, "icir": np.nan, "t_hac": np.nan, "pct_positive": np.nan, "n": len(x)}
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "icir": float(x.mean() / x.std()) if x.std() > 0 else np.nan,
        "t_hac": float(newey_west_tstat(x.to_numpy(), lags=max(horizon, 1))),
        "pct_positive": float((x > 0).mean()),
        "n": len(x),
    }


def ic_decay(scores: pd.DataFrame, px: pd.DataFrame, horizons=(1, 5, 10, 21, 63),
             convention: str = "next_open") -> pd.Series:
    """Mean IC by horizon.

    ``next_open`` (default, pass OPEN prices): return from open t+1 to open t+1+h — the execution convention
    for a score computed at close t. ``close`` (pass CLOSE prices): close t -> close t+h.
    Never use open_t -> open_{t+h} with a close-t score: the open_t -> close_t move is already known (look-ahead).
    """
    out = {}
    for h in horizons:
        fwd = px.shift(-(1 + h)) / px.shift(-1) - 1 if convention == "next_open" else px.shift(-h) / px - 1
        out[h] = ic_series(scores, fwd).mean()
    return pd.Series(out, name="mean_ic")


def quantile_returns(scores: pd.DataFrame, fwd: pd.DataFrame, q: int = 5) -> dict:
    s, f = scores.align(fwd, join="inner")
    ranks = s.rank(axis=1, pct=True)
    bucket = np.ceil(ranks * q).clip(1, q)
    rows = []
    for k in range(1, q + 1):
        rows.append(f.where(bucket == k).mean(axis=1).rename(k))
    by_q = pd.concat(rows, axis=1)
    mean = by_q.mean()
    spread = by_q[q] - by_q[1]
    mono = pd.Series(range(1, q + 1)).corr(pd.Series(mean.values), method="spearman")
    return {"by_quantile": by_q, "mean": mean, "spread": spread, "monotonicity": float(mono)}


def rank_autocorrelation(scores: pd.DataFrame, lag: int = 1) -> pd.Series:
    r = scores.rank(axis=1)
    return ic_series(r, r.shift(lag), method="pearson").rename("rank_autocorr")


def fold_ic_stats(ic: pd.Series, folds: list[np.ndarray] | list[pd.DatetimeIndex]) -> dict:
    means = []
    for f in folds:
        sub = ic.iloc[f] if isinstance(f, np.ndarray) else ic.reindex(f)
        means.append(sub.mean())
    means = np.array(means, dtype=float)
    med = np.sign(np.nanmedian(means))
    return {
        "fold_means": means,
        "sign_consistency": float(np.nanmean(np.sign(means) == med)) if len(means) else np.nan,
        "worst": float(np.nanmin(means)) if len(means) else np.nan,
    }
