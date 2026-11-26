"""Scores (C2) -> target weights (C3)  (SPEC-04 §04.5).

Row t of the output is the portfolio to hold after trading at the open of t+1. Rows between rebalance
dates are NaN (= hold, let positions drift).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from quantfund.portfolio.allocators import ALLOCATORS
from quantfund.portfolio.constraints import apply_constraints
from quantfund.risk.covariance import ledoit_wolf, sample_cov


def _context_allocators() -> dict:
    """SPEC-12 allocators that take an AllocContext (covariance AND scenario returns)."""
    from quantfund.portfolio.hierarchical import herc, nco
    from quantfund.portfolio.optim import min_cdar, min_cvar, risk_budget

    return {
        "min_cvar": min_cvar,
        "min_cdar": min_cdar,
        "risk_budget_cvar": lambda ctx: risk_budget(ctx, rm="cvar"),
        "risk_budget_cdar": lambda ctx: risk_budget(ctx, rm="cdar"),
        "nco": lambda ctx: nco(ctx, inner="inverse_variance", outer="min_variance"),
        "herc": herc,
    }


@dataclass(frozen=True)
class ConstructionConfig:
    mode: Literal["long_only_topk", "long_short_quantile", "score_weighted"] = "long_short_quantile"
    top_k: int | None = None
    quantile: float = 0.2
    allocator: str = "inverse_vol"
    gross: float = 1.0
    cov_window: int = 126
    cov_estimator: Literal["sample", "ledoit_wolf", "factor"] = "ledoit_wolf"
    rebalance: Literal["daily", "weekly", "monthly"] = "monthly"
    max_weight: float = 0.10
    net_min: float = -1.0
    net_max: float = 1.0
    min_names: int = 4
    no_trade_band: float = 0.0  # |w_target − w_prev| below this (weight units) keeps the previous weight
    extra: dict = field(default_factory=dict)


def rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Last session of each period (decision at that close).

    A date is a rebalance date iff the NEXT TRADING SESSION (from the exchange calendar, not from the data)
    falls in a different period. Using "last date present in the data" would make the final day of any
    truncated panel look like a period end — in the live runner that is every day (defect D6).
    """
    if freq == "daily" or len(dates) == 0:
        return dates
    from quantfund.core.calendar import next_session

    per = "W" if freq == "weekly" else "M"
    nxt = pd.DatetimeIndex([*dates[1:], next_session(dates[-1])])
    return dates[dates.to_period(per) != nxt.to_period(per)]


def _leg_weights(names, returns_window, cfg: ConstructionConfig, risk_model=None) -> pd.Series:
    if len(names) == 0:
        return pd.Series(dtype=float)
    sub = returns_window[names].dropna(axis=1, thresh=max(20, len(returns_window) // 2)).fillna(0.0)
    names = list(sub.columns)
    if not names:
        return pd.Series(dtype=float)
    if cfg.allocator == "equal_weight" or len(sub) < 20:
        return pd.Series(1 / len(names), index=names)
    if cfg.cov_estimator == "factor" and risk_model is not None:
        cov = risk_model.cov(names)
    elif cfg.cov_estimator in ("ledoit_wolf", "factor") and len(names) > 1:  # factor w/o a model yet -> LW
        cov = ledoit_wolf(sub)[0]
    else:
        cov = sample_cov(sub)
    cap = cfg.max_weight / max(cfg.gross, 1e-9) * 2
    ctx_allocs = _context_allocators()
    if cfg.allocator in ctx_allocs:
        from quantfund.portfolio.optim import AllocContext

        if len(names) == 1:
            return pd.Series(1.0, index=names)
        w = ctx_allocs[cfg.allocator](AllocContext(cov=cov, returns=sub, bounds=(0.0, max(cap, 1 / len(names)))))
        w = w.clip(lower=0)
        return w / w.sum() if w.sum() > 0 else pd.Series(1 / len(names), index=names)
    return ALLOCATORS[cfg.allocator](cov, max_weight=cap)


def scores_to_weights(scores: pd.DataFrame, returns: pd.DataFrame, cfg: ConstructionConfig,
                      only_dates: pd.DatetimeIndex | None = None,
                      risk_model: Callable[[pd.Timestamp], object] | None = None,
                      w_prev: pd.Series | None = None) -> pd.DataFrame:
    """Turn scores into target weights on rebalance dates.

    ``returns`` are daily (adjusted) returns used *only up to t* for covariance at each rebalance date t.
    ``risk_model(t)`` supplies the SPEC-10 factor covariance when ``cov_estimator == "factor"``.
    ``w_prev`` seeds the no-trade band (the live runner passes the current book).
    """
    rdates = rebalance_dates(scores.index, cfg.rebalance)
    if only_dates is not None:  # live runner: only today's row is needed (rows are independent)
        rdates = rdates.intersection(pd.DatetimeIndex(only_dates))
    out = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    prev = w_prev.reindex(scores.columns).fillna(0.0) if w_prev is not None else None
    for t in rdates:
        rm = risk_model(t) if (risk_model is not None and cfg.cov_estimator == "factor") else None
        s = scores.loc[t].dropna()
        if len(s) < cfg.min_names:
            out.loc[t] = 0.0
            continue
        win = returns.loc[:t].iloc[-cfg.cov_window :]
        w = pd.Series(0.0, index=scores.columns)
        if cfg.mode == "score_weighted":
            z = s - s.mean()  # leaklint: allow QL007 one date's cross-section, not a time series
            w[z.index] = z / z.abs().sum() * cfg.gross
        else:
            n = cfg.top_k or max(1, int(round(len(s) * cfg.quantile)))
            ranked = s.sort_values()
            long_names = list(ranked.index[-n:])
            if cfg.mode == "long_only_topk":
                lw = _leg_weights(long_names, win, cfg, rm)
                w[lw.index] = lw * cfg.gross
            else:
                short_names = list(ranked.index[:n])
                lw = _leg_weights(long_names, win, cfg, rm)
                sw = _leg_weights(short_names, win, cfg, rm)
                w[lw.index] += lw * cfg.gross / 2
                w[sw.index] -= sw * cfg.gross / 2
        w, _ = apply_constraints(w, cfg.max_weight, cfg.gross * 1.0000001, cfg.net_min, cfg.net_max)
        if cfg.no_trade_band > 0 and prev is not None:  # SPEC-12 §12.7: skip trades smaller than the band
            from quantfund.portfolio.hygiene import apply_no_trade_band

            w = apply_no_trade_band(w, prev, cfg.no_trade_band).reindex(scores.columns).fillna(0.0)
            w, _ = apply_constraints(w, cfg.max_weight, cfg.gross * 1.0000001, cfg.net_min, cfg.net_max)
        out.loc[t] = w
        prev = w
    return out
