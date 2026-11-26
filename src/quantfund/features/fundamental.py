"""Fundamental, insider and ownership features (SPEC-09 §09.6-§09.8). All causal: each value at date t uses only
facts whose ``available_at`` is at or before the decision time of t. Facts are keyed by ENTITY; strategies need
SYMBOL columns, so every feature is mapped through the point-in-time security master."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.data.fundamentals import latest_instant, ttm
from quantfund.data.holdings13f import breadth_and_crowding
from quantfund.data.insiders import insider_buying


def to_symbols(by_entity: pd.DataFrame, panel) -> pd.DataFrame:
    """date × entity -> date × symbol via the security master valid on each date (symbol == entity without one)."""
    syms = panel.symbols
    sm = getattr(panel, "secmaster", None)
    if sm is None:
        return by_entity.reindex(index=panel.dates, columns=syms)
    out = pd.DataFrame(np.nan, index=panel.dates, columns=syms)
    long = panel.frame[["date", "symbol"]]
    ent = sm.resolve_many("ticker", long["symbol"], long["date"])
    look = by_entity.reindex(panel.dates)
    for sym, g in long.assign(entity=ent.to_numpy()).dropna(subset=["entity"]).groupby("symbol"):
        for e, gg in g.groupby("entity"):
            if e in look.columns:
                out.loc[gg["date"].to_numpy(), sym] = look.loc[gg["date"].to_numpy(), e].to_numpy()
    return out


def gross_profitability(panel) -> pd.DataFrame:
    """Novy-Marx (2013): TTM gross profit / latest total assets."""
    ft = panel.facts["fundamentals"]
    gp = ttm(ft, "fund:gross_profit", panel.dates)
    assets = latest_instant(ft, "fund:assets", panel.dates)
    return to_symbols(gp / assets.reindex_like(gp), panel)


def earnings_yield(panel, mcap: pd.DataFrame) -> pd.DataFrame:
    """TTM net income / market cap (both known at t)."""
    ni = to_symbols(ttm(panel.facts["fundamentals"], "fund:net_income", panel.dates), panel)
    return ni / mcap.reindex_like(ni)


def insider_features(panel, window_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    buyers, dollars = insider_buying(panel.facts["form4"], panel.dates, window_days)
    return to_symbols(buyers, panel), to_symbols(dollars, panel)


def ownership_features(panel) -> tuple[pd.DataFrame, pd.DataFrame]:
    sm = panel.secmaster
    h = panel.facts["holdings13f"]
    cusips = sm.df[sm.df["id_type"] == "cusip"].set_index("id_value")["entity"].to_dict()
    breadth, crowding, _ = breadth_and_crowding(h, cusips, panel.dates)
    return to_symbols(breadth, panel), to_symbols(crowding, panel)
