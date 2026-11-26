"""Point-in-time universe (SPEC-01 §01.4; ML4T ch2 survivorship; Bernut ch7 liquidity filters)."""

from __future__ import annotations

import pandas as pd

from quantfund.data.panel import Panel


def liquid_universe(
    panel: Panel,
    min_history: int = 252,
    min_adv: float = 5e6,
    min_price: float = 5.0,
    adv_window: int = 63,
    exclude: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Boolean date×symbol eligibility using information known at close of each date only."""
    close = panel.field("close")
    dv = panel.dollar_volume()
    hist = close.notna().cumsum()
    adv = dv.rolling(adv_window, min_periods=adv_window // 2).median()
    elig = (hist >= min_history) & (adv >= min_adv) & (close >= min_price) & close.notna()
    for s in exclude:
        if s in elig:
            elig[s] = False
    return elig
