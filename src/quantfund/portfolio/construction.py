"""Scores (C2) -> target weights (C3)  (SPEC-04 §04.5).

Row t of the output is the portfolio to hold after trading at the open of t+1. Rows between rebalance
dates are NaN (= hold, let positions drift).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from quantfund.portfolio.allocators import ALLOCATORS
from quantfund.portfolio.constraints import apply_constraints
from quantfund.risk.covariance import ledoit_wolf, sample_cov


@dataclass(frozen=True)
class ConstructionConfig:
    mode: Literal["long_only_topk", "long_short_quantile", "score_weighted"] = "long_short_quantile"
    top_k: int | None = None
    quantile: float = 0.2
    allocator: str = "inverse_vol"
    gross: float = 1.0
    cov_window: int = 126
    cov_estimator: Literal["sample", "ledoit_wolf"] = "ledoit_wolf"
    rebalance: Literal["daily", "weekly", "monthly"] = "monthly"
    max_weight: float = 0.10
    net_min: float = -1.0
    net_max: float = 1.0
    min_names: int = 4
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


def _leg_weights(names, returns_window, cfg: ConstructionConfig) -> pd.Series:
    if len(names) == 0:
        return pd.Series(dtype=float)
    sub = returns_window[names].dropna(axis=1, thresh=max(20, len(returns_window) // 2)).fillna(0.0)
    names = list(sub.columns)
    if not names:
        return pd.Series(dtype=float)
    if cfg.allocator == "equal_weight" or len(sub) < 20:
        return pd.Series(1 / len(names), index=names)
    cov = ledoit_wolf(sub)[0] if cfg.cov_estimator == "ledoit_wolf" and len(names) > 1 else sample_cov(sub)
    return ALLOCATORS[cfg.allocator](cov, max_weight=cfg.max_weight / max(cfg.gross, 1e-9) * 2)


def scores_to_weights(scores: pd.DataFrame, returns: pd.DataFrame, cfg: ConstructionConfig,
                      only_dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Turn scores into target weights on rebalance dates.

    ``returns`` are daily (adjusted) returns used *only up to t* for covariance at each rebalance date t.
    """
    rdates = rebalance_dates(scores.index, cfg.rebalance)
    if only_dates is not None:  # live runner: only today's row is needed (rows are independent)
        rdates = rdates.intersection(pd.DatetimeIndex(only_dates))
    out = pd.DataFrame(np.nan, index=scores.index, columns=scores.columns)
    for t in rdates:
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
                lw = _leg_weights(long_names, win, cfg)
                w[lw.index] = lw * cfg.gross
            else:
                short_names = list(ranked.index[:n])
                lw = _leg_weights(long_names, win, cfg)
                sw = _leg_weights(short_names, win, cfg)
                w[lw.index] += lw * cfg.gross / 2
                w[sw.index] -= sw * cfg.gross / 2
        w, _ = apply_constraints(w, cfg.max_weight, cfg.gross * 1.0000001, cfg.net_min, cfg.net_max)
        out.loc[t] = w
    return out
