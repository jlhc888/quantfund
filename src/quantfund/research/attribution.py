"""Neutralisation, factor attribution, placebo portfolios and research gate G2b (SPEC-10 §10.4).

First principle — edge vs exposure: a cross-sectional "alpha" that is really size, momentum or beta is a known
risk premium (cheap to replicate, crowded, lost in factor drawdowns). The incremental value of a signal is the
part that survives neutralisation against the risk model's factors — except the factors the pre-registration
names as the INTENDED edge (a momentum strategy is not penalised for momentum exposure).

Conventions: book returns are Σ_i w_{t,i} · r_{t+1→t+2,i} (decided at close t, traded at the next open), the same
convention as the factor returns, so attribution regressions are aligned by construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pydantic import BaseModel

from quantfund.research.ic import ic_series
from quantfund.research.stats import newey_west_tstat


def _factor_cols(B: pd.DataFrame, factors: Sequence[str]) -> list[str]:
    styles = {"size", "momentum", "reversal", "volatility", "liquidity", "beta", "value", "quality"}
    out = []
    for f in factors:
        if f == "sector":
            out += [c for c in B.columns if c != "market" and c not in styles]
        elif f in B.columns:
            out.append(f)
    return out


def neutralize(scores: pd.DataFrame, fm, factors: Sequence[str]) -> pd.DataFrame:
    """Per date: residual of an OLS of the cross-section of scores on [1, selected exposures]."""
    out = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    for t in scores.index:
        s = scores.loc[t].dropna()
        if len(s) < 5:
            continue
        B = fm.exposures(t)
        idx = s.index.intersection(B.index)
        if len(idx) < 5:
            continue
        cols = _factor_cols(B, factors)
        X = np.column_stack([np.ones(len(idx)), B.loc[idx, cols].to_numpy(float)]) if cols else np.ones((len(idx), 1))
        y = s.loc[idx].to_numpy(float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out.loc[t, idx] = y - X @ beta
    return out


def residual_ic(scores: pd.DataFrame, fwd: pd.DataFrame, fm, factors: Sequence[str],
                method: str = "spearman") -> pd.Series:
    return ic_series(neutralize(scores, fm, factors), fwd, method=method)


@dataclass
class AttributionResult:
    alpha_ann: float
    alpha_t: float
    betas: pd.Series
    t_stats: pd.Series
    r2: float
    n: int
    rolling_betas: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> dict:
        return {"alpha_ann": self.alpha_ann, "alpha_t": self.alpha_t, "r2": self.r2, "n": self.n,
                "betas": self.betas.round(4).to_dict(), "t_stats": self.t_stats.round(2).to_dict()}


def attribute(returns: pd.Series, factor_returns: pd.DataFrame, hac_lags: int = 5, periods: int = 252,
              rolling: int | None = None) -> AttributionResult:
    """r_t = α + Σ β_k f_{k,t} + e_t with HAC (Newey-West) standard errors."""
    df = pd.concat([returns.rename("_r"), factor_returns], axis=1, join="inner").dropna()
    X = sm.add_constant(df.drop(columns="_r"))
    res = sm.OLS(df["_r"], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})  # leaklint: allow QL004 in-sample attribution by design
    rb = pd.DataFrame()
    if rolling and len(df) > rolling:
        rows = {}
        for i in range(rolling, len(df) + 1, max(1, rolling // 4)):
            sub = df.iloc[i - rolling : i]
            rows[sub.index[-1]] = sm.OLS(sub["_r"], sm.add_constant(sub.drop(columns="_r"))).fit().params.drop("const")  # leaklint: allow QL004 rolling in-sample attribution
        rb = pd.DataFrame(rows).T
    return AttributionResult(alpha_ann=float(res.params["const"] * periods), alpha_t=float(res.tvalues["const"]),
                             betas=res.params.drop("const"), t_stats=res.tvalues.drop("const"), r2=float(res.rsquared),
                             n=int(res.nobs), rolling_betas=rb)


def book_returns(weights: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Daily returns of a target-weight book held between rebalances (weights forward-filled, no drift)."""
    w = weights.ffill().fillna(0.0)
    r = (w * fwd.reindex_like(w).fillna(0.0)).sum(axis=1)
    return r[w.abs().sum(axis=1) > 0]


def _sharpe(r: pd.Series, periods: int = 252) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def placebo(universe_returns: pd.DataFrame, top_k: int, rebalance: pd.DatetimeIndex, n_sims: int = 500,
            long_short: bool = True, seed: int = 0, eligible: pd.DataFrame | None = None) -> pd.DataFrame:
    """Random top-k (and bottom-k) equal-weight books from the same universe on the same rebalance schedule.
    Reproducible from ``seed``. Returns one row per simulation with its Sharpe."""
    rng = np.random.default_rng(seed)
    cols = universe_returns.columns
    rows = []
    for k in range(n_sims):
        W = pd.DataFrame(np.nan, index=universe_returns.index, columns=cols)
        for t in rebalance:
            if t not in W.index:
                continue
            avail = cols[eligible.loc[t].fillna(False).to_numpy()] if eligible is not None else \
                cols[universe_returns.loc[:t].iloc[-1].notna().to_numpy()]
            if len(avail) < 2 * top_k if long_short else len(avail) < top_k:
                continue
            pick = rng.permutation(len(avail))
            w = pd.Series(0.0, index=cols)
            w[avail[pick[:top_k]]] = (0.5 if long_short else 1.0) / top_k
            if long_short:
                w[avail[pick[top_k: 2 * top_k]]] = -0.5 / top_k
            W.loc[t] = w
        rows.append({"sim": k, "sharpe": _sharpe(book_returns(W, universe_returns))})
    return pd.DataFrame(rows)


class FactorExposureBounds(BaseModel):
    bounds: dict[str, tuple[float, float]] = {s: (-0.25, 0.25) for s in
                                              ("size", "momentum", "reversal", "volatility", "liquidity", "beta")}


def exposure_compliance(weights: pd.DataFrame, fm, bounds: FactorExposureBounds, intended: Sequence[str] = ()
                        ) -> tuple[float, pd.DataFrame]:
    """Share of rebalances whose UNINTENDED style exposures (in σ units, Bᵀw) are all within bounds."""
    rows = {}
    for t in weights.dropna(how="all").index:
        w = weights.loc[t].fillna(0.0)
        w = w[w != 0]
        if w.empty:
            continue
        B = fm.exposures(t)
        x = B.reindex(w.index).fillna(0.0).T @ w
        rows[t] = x
    X = pd.DataFrame(rows).T
    if X.empty:
        return float("nan"), X
    ok = pd.Series(True, index=X.index)
    for f, (lo, hi) in bounds.bounds.items():
        if f in X.columns and f not in intended:
            ok &= X[f].between(lo, hi)
    return float(ok.mean()), X


def g2b_report(scores: pd.DataFrame, weights: pd.DataFrame, fm, intended: Sequence[str] = (),
               bounds: FactorExposureBounds | None = None, hac_lags: int = 5, n_placebo: int = 200,
               seed: int = 0, top_k: int | None = None) -> dict:
    """Gate G2b (SPEC-10 §10.4). Every check must pass:
      1. residual IC t_HAC ≥ 2, or (raw IC t_HAC ≥ 2 and residual IC ≥ 50% of raw IC);
      2. alpha t_HAC ≥ 2 against the model's factor returns (book returns, next-open convention);
      3. book Sharpe above the 95th percentile of the same-universe placebo;
      4. unintended style exposures within bounds in ≥ 95% of rebalances."""
    if fm.f is None:
        fm.fit()  # leaklint: allow QL004 per-date cross-sections
    fwd = fm.next_open_returns()
    styles = list(fm.styles_)
    neutral = ["market", "sector", *[s for s in styles if s not in intended]]
    raw_ic = ic_series(scores, fwd)
    res_ic = residual_ic(scores, fwd, fm, neutral)
    t_raw = newey_west_tstat(raw_ic.dropna().to_numpy(), hac_lags)
    t_res = newey_west_tstat(res_ic.dropna().to_numpy(), hac_lags)
    m_raw, m_res = float(raw_ic.mean()), float(res_ic.mean())
    ic_ok = t_res >= 2 or (t_raw >= 2 and m_raw > 0 and m_res >= 0.5 * m_raw)

    r = book_returns(weights, fwd).dropna()
    fr = fm.f.drop(columns=[c for c in fm.f.columns if c in intended], errors="ignore")
    att = attribute(r, fr, hac_lags)
    alpha_ok = att.alpha_t >= 2

    rd = weights.dropna(how="all").index
    k = top_k or max(1, int(round((weights.loc[rd] > 0).sum(axis=1).median())))
    pl = placebo(fwd, k, rd, n_placebo, long_short=bool((weights.loc[rd] < 0).any().any()), seed=seed)
    sr = _sharpe(r)
    p95 = float(pl["sharpe"].quantile(0.95))
    placebo_ok = sr > p95

    share, X = exposure_compliance(weights, fm, bounds or FactorExposureBounds(), intended)
    exp_ok = bool(share >= 0.95)
    checks = {"residual_ic": bool(ic_ok), "alpha": bool(alpha_ok), "placebo": bool(placebo_ok), "exposures": exp_ok}
    return {"passed": all(checks.values()), "checks": checks,
            "raw_ic": m_raw, "raw_ic_t": t_raw, "residual_ic": m_res, "residual_ic_t": t_res,
            "alpha_ann": att.alpha_ann, "alpha_t": att.alpha_t, "attribution": att.to_dict(),
            "sharpe": sr, "placebo_p95": p95, "placebo_seed": seed, "exposure_share_in_bounds": share,
            "mean_exposures": X.mean().round(3).to_dict() if len(X) else {}}
