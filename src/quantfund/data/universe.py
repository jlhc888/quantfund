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


def pit_universe(panel: Panel, secmaster=None, **kw) -> pd.DataFrame:
    """``liquid_universe`` AND the symbol resolves to an entity in the security master on that date (SPEC-17
    §17.1): a symbol outside every validity interval (not yet listed, already dead, or unknown) is never eligible."""
    elig = liquid_universe(panel, **kw)
    sm = secmaster if secmaster is not None else getattr(panel, "secmaster", None)
    if sm is None:
        return elig
    long = elig.stack().rename("ok").reset_index()
    long.columns = ["date", "symbol", "ok"]
    ent = sm.resolve_many("ticker", long["symbol"], long["date"])
    long["ok"] = long["ok"] & ent.notna().to_numpy()
    return long.pivot(index="date", columns="symbol", values="ok").reindex_like(elig).fillna(False).astype(bool)
