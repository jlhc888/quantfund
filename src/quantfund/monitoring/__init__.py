"""Live monitoring: rolling metrics and tiered alerts (SPEC-06 §06.9; ML4T ch26).

Every alert level maps to an action (avoid alert fatigue): WATCH -> log; WARNING -> investigate / consider
reducing; CRITICAL -> protective action (kill-switch level chosen by the operator or a pre-set rule).
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np
import pandas as pd


class AlertLevel(IntEnum):
    OK = 0
    WATCH = 1
    WARNING = 2
    CRITICAL = 3


def rolling_sharpe(r: pd.Series, window: int) -> pd.Series:
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(252)


def rolling_metrics(r: pd.Series, windows=(21, 63, 126)) -> pd.DataFrame:
    out = {}
    for w in windows:
        out[f"sharpe_{w}"] = rolling_sharpe(r, w)
        out[f"vol_{w}"] = r.rolling(w).std() * np.sqrt(252)
        out[f"hit_{w}"] = (r > 0).rolling(w).mean()
    eq = (1 + r.fillna(0)).cumprod()
    out["drawdown"] = eq / eq.cummax() - 1
    return pd.DataFrame(out)


def alert_level(live_returns: pd.Series, expected_sharpe: float, historical_max_dd: float,
                window: int = 63) -> AlertLevel:
    r = live_returns.dropna()
    if len(r) < window:
        return AlertLevel.OK
    rs = rolling_sharpe(r, window)
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).iloc[-1])
    cur = float(rs.iloc[-1])
    if cur < 0 and dd < historical_max_dd:
        return AlertLevel.CRITICAL
    if len(rs.dropna()) >= 2 and (rs.dropna().iloc[-2:] < 0.5).all():
        return AlertLevel.WARNING
    if cur < expected_sharpe - 0.5:
        return AlertLevel.WATCH
    return AlertLevel.OK


def realization_ratio(live_sharpe: float, backtest_sharpe: float) -> float:
    return live_sharpe / backtest_sharpe if backtest_sharpe else np.nan
