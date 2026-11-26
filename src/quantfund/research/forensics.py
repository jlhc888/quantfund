"""Backtest forensics — automated red flags (SPEC-03 §03.5; Hands-On ch11).

Passing these is necessary, not sufficient: a look-ahead bug can pass every results-based check, so the
code audit (shift, normalisation, resampling, preprocessing) is still mandatory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantfund.research.stats import sharpe


@dataclass(frozen=True)
class Flag:
    name: str
    value: float
    threshold: float
    severity: str  # "ERROR" | "WARN"

    def __str__(self) -> str:
        return f"[{self.severity}] {self.name}: {self.value:.3f} (threshold {self.threshold})"


def _cagr(r: pd.Series) -> float:
    eq = (1 + r).prod()
    return float(eq ** (252 / len(r)) - 1) if len(r) else np.nan


def _mdd(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def red_flags(returns: pd.Series, benchmark: pd.Series | None = None) -> list[Flag]:
    r = returns.dropna()
    flags: list[Flag] = []
    sr = sharpe(r)
    if sr > 2.0:
        flags.append(Flag("sharpe_high", sr, 2.0, "ERROR"))
    elif sr > 1.5:
        flags.append(Flag("sharpe_high", sr, 1.5, "WARN"))
    active = r[r != 0]
    if len(active) and (wr := float((active > 0).mean())) > 0.65:
        flags.append(Flag("win_rate_high", wr, 0.65, "WARN"))
    cagr, mdd = _cagr(r), _mdd(r)
    if cagr > 0 and abs(mdd) < 0.5 * cagr:
        flags.append(Flag("mdd_too_small", abs(mdd) / cagr, 0.5, "ERROR"))
    m = (1 + r).resample("ME").prod() - 1
    pos = m[m > 0].sort_values(ascending=False)
    if len(pos) >= 10 and m.sum() > 0:
        top = pos.iloc[: max(1, len(pos) // 10)].sum()
        share = float(top / m.sum())
        if share > 0.5:
            flags.append(Flag("profit_concentration", share, 0.5, "WARN"))
    if len(m) >= 24:
        roll12 = (1 + m).rolling(12).apply(np.prod, raw=True) - 1
        frac = float((roll12.dropna() > 0).mean())
        if frac < 0.6:
            flags.append(Flag("rolling_12m_consistency", frac, 0.6, "WARN"))
    if benchmark is not None and len(m) >= 48:
        bm = (1 + benchmark.reindex(r.index).fillna(0)).resample("ME").prod() - 1
        s36 = (1 + m).rolling(36).apply(np.prod, raw=True)
        b36 = (1 + bm).rolling(36).apply(np.prod, raw=True)
        beat = (s36 > b36)[s36.notna()]
        if len(beat) and (frac := float(beat.mean())) < 0.6:
            flags.append(Flag("rolling_3y_vs_bench", frac, 0.6, "WARN"))
    years = len(r) / 252
    if years < 3:
        flags.append(Flag("short_sample", years, 3.0, "WARN"))
    return flags


def lint_signal(signal: pd.DataFrame, tol: float = 0.05) -> list[str]:
    """Detect columns that look full-sample standardised (mean≈0 and std≈1 over the whole sample)."""
    out = []
    for c in signal.columns:
        x = signal[c].dropna()
        if len(x) > 100 and abs(x.mean()) < tol and abs(x.std() - 1) < tol:
            out.append(c)
    return out
