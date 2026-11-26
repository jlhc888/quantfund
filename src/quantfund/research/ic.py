"""Information-coefficient analysis (SPEC-03 §03.1; ML4T ch7, Cookbook ch10 / Alphalens).

IC_t = Spearman rank correlation, across assets, between the score known at t and the forward return.
Rules of thumb: mean IC 0.05 good, 0.10 excellent; IR ~ IC * sqrt(breadth).
"""

from __future__ import annotations

from dataclasses import dataclass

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
    """Naive and HAC t side by side (SPEC-11 §11.2): overlapping labels make naive t far too large."""
    return _with_inflation(_ic_summary(ic, horizon))


def _ic_summary(ic: pd.Series, horizon: int = 1) -> dict:
    x = ic.dropna()
    if len(x) < 3:
        return {"mean": np.nan, "std": np.nan, "icir": np.nan, "t_hac": np.nan, "t_naive": np.nan,
                "hac_inflation": np.nan, "pct_positive": np.nan, "n": len(x)}
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "icir": float(x.mean() / x.std()) if x.std() > 0 else np.nan,
        "t_hac": float(newey_west_tstat(x.to_numpy(), lags=max(horizon, 1))),
        "t_naive": float(x.mean() / x.std() * np.sqrt(len(x))) if x.std() > 0 else np.nan,
        "pct_positive": float((x > 0).mean()),
        "n": len(x),
    }


def _with_inflation(d: dict) -> dict:
    d["hac_inflation"] = (d["t_naive"] / d["t_hac"]) if d.get("t_hac") and np.isfinite(d["t_hac"]) else np.nan
    return d


def ic_decay(scores: pd.DataFrame, px: pd.DataFrame, horizons=(1, 5, 10, 21, 63),
             convention: str = "next_open") -> pd.Series:
    """Mean IC by horizon.

    ``next_open`` (default, pass OPEN prices): return from open t+1 to open t+1+h — the execution convention
    for a score computed at close t. ``close`` (pass CLOSE prices): close t -> close t+h.
    Never use open_t -> open_{t+h} with a close-t score: the open_t -> close_t move is already known (look-ahead).
    """
    out = {}
    for h in horizons:
        fwd = px.shift(-(1 + h)) / px.shift(-1) - 1 if convention == "next_open" else px.shift(-h) / px - 1  # leaklint: allow QL001 evaluation-only forward returns, never a signal input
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


# ---------------------------------------------------------------------------------------------- SPEC-11 §11.2
def factor_uniqueness(score: pd.DataFrame, library: dict[str, pd.DataFrame]) -> pd.Series:
    """|Mean per-date rank correlation| of a candidate with each existing factor (breadth counts only independent
    bets: IR ≈ IC·sqrt(BR)). |mean ρ_t|, not mean |ρ_t|: the latter has a noise floor of ≈ sqrt(2/π)/sqrt(N)
    (0.15 for 30 names) even for independent factors; redundancy is a CONSISTENT correlation."""
    return pd.Series({k: float(abs(ic_series(score, v).mean())) for k, v in library.items()}, name="uniqueness")


def capacity_estimate(weights: pd.DataFrame, adv_usd: pd.DataFrame, max_pct_adv: float = 0.05) -> float:
    """Largest NAV at which no rebalance trade exceeds ``max_pct_adv`` of that name's ADV (median over rebalances).

    trade_t,i / NAV = |Δw_t,i|  ->  NAV_max = min_i (max_pct_adv · ADV_i / |Δw_i|) per rebalance date.
    """
    w = weights.dropna(how="all").fillna(0.0)
    dw = w.diff().abs()
    dw.iloc[0] = w.iloc[0].abs()
    adv = adv_usd.reindex_like(dw).shift(1)  # ADV known before the trade
    with np.errstate(divide="ignore", invalid="ignore"):
        per = (max_pct_adv * adv / dw.where(dw > 1e-9)).min(axis=1)
    per = per.replace([np.inf, -np.inf], np.nan).dropna()
    return float(per.median()) if len(per) else float("inf")


@dataclass(frozen=True)
class TriageFlag:
    name: str
    value: float
    threshold: float
    severity: str


def ic_tripwires(ic_by_h: pd.Series, mean_ic: float, max_ic: float = 0.10) -> list[TriageFlag]:
    """Implausible or non-decaying IC is far more often a bug (leakage) than alpha (skills: IC > 0.10 => suspect)."""
    out = []
    if np.isfinite(mean_ic) and abs(mean_ic) > max_ic:
        out.append(TriageFlag("ic_implausible", float(mean_ic), max_ic, "ERROR"))
    x = ic_by_h.dropna()
    if len(x) >= 2 and abs(x.iloc[0]) > 0.02 and abs(x.iloc[-1]) >= 0.9 * abs(x.iloc[0]) and x.index[-1] >= 4 * x.index[0]:
        out.append(TriageFlag("non_decaying_ic", float(x.iloc[-1] / x.iloc[0]), 0.9, "WARN"))
    return out


def _permute_within_rows(a: np.ndarray, rng) -> np.ndarray:
    out = a.copy()
    for i in range(out.shape[0]):
        m = np.isfinite(out[i])
        if m.sum() > 1:
            out[i, m] = rng.permutation(out[i, m])
    return out


def ic_triage(scores: pd.DataFrame, fwd: pd.DataFrame, *, horizon: int, random_control: bool = True,
              n_controls: int = 50, seed: int = 0, split: float = 0.5) -> dict:
    """IC against an EMPIRICAL null (Vibe-Trading strict bench). Controls permute scores across symbols within each
    date, preserving coverage and time structure. For h > 1 only every h-th date is used (non-overlapping labels).

    verdict: ALIVE (beats null p95 in train AND validation) | REVERSED (below null p5) | TRAIN_ONLY |
             INCONCLUSIVE (beats the null overall but not in both halves) | NOISE
    """
    s, f = scores.align(fwd, join="inner")
    keep = s.notna().sum(axis=1) >= 5
    s, f = s[keep].iloc[:: max(horizon, 1)], f[keep].iloc[:: max(horizon, 1)]
    cut = int(len(s) * split)
    halves = {"train": slice(0, cut), "valid": slice(cut, len(s))}
    obs = {k: float(ic_series(s.iloc[v], f.iloc[v]).mean()) for k, v in halves.items()}
    obs["all"] = float(ic_series(s, f).mean())
    out = {"ic_mean": obs["all"], "ic_train": obs["train"], "ic_valid": obs["valid"], "n_dates": len(s)}
    if not random_control:
        return out
    rng = np.random.default_rng(seed)
    arr = s.to_numpy(float)
    null = {k: [] for k in ("train", "valid", "all")}
    for _ in range(n_controls):
        perm = pd.DataFrame(_permute_within_rows(arr, rng), index=s.index, columns=s.columns)
        for k, v in halves.items():
            null[k].append(float(ic_series(perm.iloc[v], f.iloc[v]).mean()))
        null["all"].append(float(ic_series(perm, f).mean()))
    q = {k: (np.nanquantile(v, 0.05), np.nanquantile(v, 0.95)) for k, v in null.items()}
    if obs["train"] > q["train"][1] and obs["valid"] > q["valid"][1]:
        verdict = "ALIVE"
    elif obs["all"] < q["all"][0]:
        verdict = "REVERSED"
    elif obs["train"] > q["train"][1]:
        verdict = "TRAIN_ONLY"
    elif obs["all"] > q["all"][1]:
        verdict = "INCONCLUSIVE"  # significant overall, but a half is underpowered: shorten h or add data
    else:
        verdict = "NOISE"
    out.update({"null_ic_mean": float(np.nanmean(null["all"])), "null_ic_p95": float(q["all"][1]),
                "null_ic_p05": float(q["all"][0]),
                "p_value": float((np.array(null["all"]) >= obs["all"]).mean()), "verdict": verdict})
    return out
