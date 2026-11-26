"""Path-dependent risk overlays (SPEC-05 §05.4; Bernut ch8-9, ML4T ch17/19).

An overlay maps the realised equity curve *so far* to a gross-exposure multiplier. The backtest engine and
the live runner call it with history up to the decision date only, so it cannot look ahead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from quantfund.risk.limits import LADDER_GROSS_MULT, drawdown_ladder


class Overlay(Protocol):
    def __call__(self, equity: pd.Series) -> float: ...


@dataclass(frozen=True)
class RiskAppetite:
    """Bernut's drawdown oscillator: full risk at the equity peak, min risk at the drawdown tolerance.

    risk = min_risk + (max_risk - min_risk) * EWM(1 - min(dd/dd_tol, 1), span) ** power
    aggressive (power<1): re-risk fast; conservative (power>1): re-risk slowly; linear: power=1.
    """

    dd_tol: float = -0.15
    min_risk: float = 0.25
    max_risk: float = 1.0
    span: int = 20
    shape: Literal["aggressive", "conservative", "linear"] = "conservative"
    dd_window: int | None = None

    def series(self, equity: pd.Series) -> pd.Series:
        peak = equity.cummax() if self.dd_window is None else equity.rolling(self.dd_window, min_periods=1).max()
        dd = equity / peak - 1
        norm = 1 - np.minimum(dd / self.dd_tol, 1.0)
        smooth = norm.ewm(span=self.span, adjust=False).mean()
        power = {"aggressive": self.min_risk / self.max_risk, "conservative": self.max_risk / self.min_risk,
                 "linear": 1.0}[self.shape]
        return self.min_risk + (self.max_risk - self.min_risk) * smooth.clip(0, 1) ** power

    def __call__(self, equity: pd.Series) -> float:
        if len(equity) < 2:
            return self.max_risk
        return float(self.series(equity).iloc[-1])


@dataclass(frozen=True)
class VolTarget:
    """scale = min(target / realised_vol, max_leverage), realised vol from EWMA of portfolio returns."""

    target: float = 0.10
    halflife: int = 20
    max_leverage: float = 1.5
    min_obs: int = 20

    def __call__(self, equity: pd.Series) -> float:
        r = equity.pct_change().dropna()
        if len(r) < self.min_obs:
            return 1.0
        vol = float(np.sqrt((r**2).ewm(halflife=self.halflife).mean().iloc[-1] * 252))
        return float(min(self.target / vol, self.max_leverage)) if vol > 0 else 1.0


@dataclass(frozen=True)
class DrawdownLadder:
    def __call__(self, equity: pd.Series) -> float:
        dd = float(equity.iloc[-1] / equity.cummax().iloc[-1] - 1) if len(equity) else 0.0
        return LADDER_GROSS_MULT[drawdown_ladder(dd)]


@dataclass(frozen=True)
class Compose:
    overlays: tuple

    def __call__(self, equity: pd.Series) -> float:
        m = 1.0
        for o in self.overlays:
            m *= o(equity)
        return m
