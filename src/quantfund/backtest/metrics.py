"""Performance metrics (SPEC-06 §06.2; ML4T ch16, Hands-On ch7, Bernut ch5/9).

Sharpe uses ARITHMETIC annualisation (mean*252 / std*sqrt(252)); this is stated in every report because
the geometric variant differs (Hands-On ch7: 0.752 vs 0.715 on the same series).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from quantfund.risk.measures import historical_cvar, historical_var, max_drawdown, max_drawdown_duration, ulcer_index

P = 252


def performance(returns: pd.Series, benchmark: pd.Series | None = None, turnover: pd.Series | None = None,
                periods: int = P) -> dict:
    r = returns.dropna()
    n = len(r)
    if n < 2:
        return {}
    eq = (1 + r).prod()
    cagr = eq ** (periods / n) - 1
    vol = r.std() * np.sqrt(periods)
    sharpe = r.mean() / r.std() * np.sqrt(periods) if r.std() > 0 else np.nan
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(periods)
    mdd = max_drawdown(r)
    ui = ulcer_index(r)
    active = r[r != 0]
    wins, losses = active[active > 0], active[active < 0]
    win_rate = len(wins) / len(active) if len(active) else np.nan
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.nan
    payoff = wins.mean() / abs(losses.mean()) if len(wins) and len(losses) else np.nan
    q95, q05 = np.quantile(r, 0.95), np.quantile(r, 0.05)
    tail = abs(q95) / abs(q05) if q05 != 0 else np.nan
    out = {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": (r.mean() * periods) / downside if downside > 0 else np.nan,
        "max_drawdown": mdd,
        "max_dd_duration": max_drawdown_duration(r),
        "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "ulcer_index": ui,
        "upi": cagr / ui if ui > 0 else np.nan,
        "hit_rate": win_rate,
        "profit_factor": pf,
        "payoff_ratio": payoff,
        "expectancy": (win_rate * wins.mean() + (1 - win_rate) * losses.mean()) if len(wins) and len(losses) else np.nan,
        "tail_ratio": tail,
        "common_sense_ratio": pf * tail if np.isfinite(pf) and np.isfinite(tail) else np.nan,
        "var95": historical_var(r),
        "cvar95": historical_cvar(r),
        "skew": float(stats.skew(r)),
        "kurtosis": float(stats.kurtosis(r, fisher=False)),
        "n_days": n,
    }
    if turnover is not None:
        t = turnover.reindex(r.index).fillna(0)
        out["avg_daily_turnover"] = float(t.mean())
        out["annual_turnover"] = float(t.mean() * periods)
    if benchmark is not None:
        b = benchmark.reindex(r.index).fillna(0)
        cov = np.cov(r, b)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
        act = r - b
        te = act.std() * np.sqrt(periods)
        out.update({
            "beta": beta,
            "alpha_ann": (r.mean() - beta * b.mean()) * periods,
            "tracking_error": te,
            "information_ratio": act.mean() * periods / te if te > 0 else np.nan,
            "bench_sharpe": b.mean() / b.std() * np.sqrt(periods) if b.std() > 0 else np.nan,
        })
    return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in out.items()}


def format_metrics(m: dict) -> str:
    pct = {"cagr", "vol", "max_drawdown", "var95", "cvar95", "hit_rate", "alpha_ann", "tracking_error",
           "avg_daily_turnover", "ulcer_index"}
    lines = []
    for k, v in m.items():
        if isinstance(v, float):
            lines.append(f"  {k:<22} {v:>10.2%}" if k in pct else f"  {k:<22} {v:>10.3f}")
        else:
            lines.append(f"  {k:<22} {v!s:>10}")
    return "\n".join(lines)
