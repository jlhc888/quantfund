"""Relative (benchmark- and currency-adjusted) series (SPEC-02 §02.5; Bernut ch3).

Why relative?  Absolute series are dominated by the market: in a bull market 80-90% of stocks look bullish.
Relative to the benchmark, roughly half the universe is always under/out-performing, which gives a steady
supply of long *and* short candidates with low market correlation.

FX convention (fixes the book's EURUSD bug): ``fx`` must be quoted as LOCAL units per 1 FUND-currency unit,
so converting a local price to fund currency is always a division.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def relative_price(
    px: pd.DataFrame | pd.Series,
    bench: pd.Series,
    fx: pd.DataFrame | pd.Series | None = None,
    rebase: bool = True,
):
    p = px / fx if fx is not None else px
    rel = p.div(bench, axis=0) if isinstance(p, pd.DataFrame) else p / bench
    if rebase:
        b0 = bench.loc[bench.first_valid_index()]
        rel = rel * b0
    return rel


def relative_ohlc(ohlc: dict[str, pd.DataFrame], bench_close: pd.Series) -> dict[str, pd.DataFrame]:
    return {k: (relative_price(v, bench_close) if k != "volume" else v) for k, v in ohlc.items()}


def relative_log_returns(px: pd.DataFrame, bench: pd.Series) -> pd.DataFrame:
    return np.log(px / px.shift(1)).sub(np.log(bench / bench.shift(1)), axis=0)
