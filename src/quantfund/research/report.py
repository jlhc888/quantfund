"""Tear sheet: gross/net metrics, cost grid, break-even, regime slices, PSR/DSR, red flags (SPEC-03 §03.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.backtest.metrics import performance
from quantfund.costs.models import break_even_cost
from quantfund.research.forensics import red_flags
from quantfund.research.stats import deflated_sharpe, min_track_record_length, probabilistic_sharpe, sharpe


def regime_labels(bench_close: pd.Series) -> pd.Series:
    """PIT regimes (ML4T ch16): trailing 60d vol vs expanding median x 6m trend vs expanding median."""
    r = bench_close.pct_change()
    vol = r.rolling(60).std()
    trend = bench_close.pct_change(126)
    hi_vol = vol > vol.expanding(252).median()
    up = trend > trend.expanding(252).median()
    lab = np.select([~hi_vol & up, hi_vol & up, hi_vol & ~up, ~hi_vol & ~up],
                    ["risk_on", "caution", "crisis", "recovery"], "n/a")
    out = pd.Series(lab, index=bench_close.index)
    out[vol.isna() | trend.isna()] = "n/a"
    return out


def regime_slices(returns: pd.Series, labels: pd.Series) -> pd.DataFrame:
    rows = {}
    lab = labels.reindex(returns.index).shift(1)  # label known before the day's return
    for k in ["risk_on", "caution", "crisis", "recovery"]:
        x = returns[lab == k]
        if len(x) > 20:
            rows[k] = {"pct_time": len(x) / len(returns), "ann_ret": x.mean() * 252, "sharpe": sharpe(x),
                       "worst_day": x.min()}
    return pd.DataFrame(rows).T


def tearsheet(result, panel_bench: pd.Series | None, cost_grid: dict[float, pd.Series] | None = None,
              n_trials: int = 1, title: str = "Strategy") -> str:
    r = result.returns.iloc[1:]
    bench_r = panel_bench.pct_change().reindex(r.index) if panel_bench is not None else None
    net = performance(r, bench_r, result.turnover)
    gross = performance(result.gross_returns.iloc[1:])
    be = break_even_cost(result.gross_returns.iloc[1:], result.turnover.iloc[1:])
    lines = [f"# {title}", "", "Sharpe = arithmetic annualisation (mean*252 / std*sqrt(252)), rf = 0.", "",
             "| metric | net | gross |", "|---|---|---|"]
    for k in ["cagr", "vol", "sharpe", "sortino", "max_drawdown", "calmar", "upi", "hit_rate", "profit_factor",
              "tail_ratio", "common_sense_ratio", "cvar95"]:
        lines.append(f"| {k} | {net.get(k, np.nan):.4f} | {gross.get(k, np.nan):.4f} |")
    lines += ["", f"- annual turnover: {net.get('annual_turnover', np.nan):.2f}x",
              f"- break-even cost (one-way, per $ traded): {be * 1e4:.1f} bps",
              f"- total costs paid: {result.costs.sum():,.0f}"]
    if bench_r is not None:
        lines += [f"- beta {net['beta']:.3f} · alpha {net['alpha_ann']:.2%} · IR {net['information_ratio']:.3f} "
                  f"· benchmark Sharpe {net['bench_sharpe']:.3f}"]
    psr = probabilistic_sharpe(r)
    dsr = deflated_sharpe(r, n_trials)
    mtrl = min_track_record_length(r)
    lines += ["", "## Inference", f"- PSR(SR>0): {psr:.3f}", f"- DSR (n_trials={n_trials}): {dsr:.3f}",
              f"- MinTRL: {mtrl / 252:.1f} years (have {len(r) / 252:.1f})"]
    if cost_grid:
        lines += ["", "## Cost sensitivity (net Sharpe)", "| cost x | Sharpe | CAGR |", "|---|---|---|"]
        for k, rr in cost_grid.items():
            p = performance(rr.iloc[1:])
            lines.append(f"| {k} | {p['sharpe']:.3f} | {p['cagr']:.2%} |")
    if panel_bench is not None:
        rs = regime_slices(r, regime_labels(panel_bench))
        if len(rs):
            lines += ["", "## Regime slices (PIT labels)", "```", rs.to_string(float_format=lambda x: f"{x:.3f}"), "```"]
    flags = red_flags(r, bench_r)
    lines += ["", "## Forensic red flags"] + ([f"- {f}" for f in flags] or ["- none"])
    return "\n".join(lines)
