"""Congressional trading features (SPEC-17 §17.5).

``congress_net_buyers``: per date × symbol, distinct members buying minus distinct members selling, each trade
counted from the first decision close at or after its ``available_at`` for ``window_days`` calendar days. The
window starts at DISCLOSURE, not at the trade: trades arrive up to 45 days late, and a window anchored on the trade
date would have expired before most of them became public.

Tickers resolve through the point-in-time security master as of the TRADE date (``exch_ticker``, else the panel
``ticker``), so a reused ticker never lands on the wrong company. Rows that do not resolve (funds, bonds, private
holdings, unknown tickers) are dropped and counted: the resolution rate is part of every report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.core.calendar import close_time_utc
from quantfund.data.insiders import _intervals_to_grid
from quantfund.features.fundamental import to_symbols

SIGN = {"purchase": 1, "sale": -1, "partial_sale": -1}


def resolve_entities(rows: pd.DataFrame, sm) -> pd.Series:
    """Entity per row on its trade date: exch_ticker first, then the panel ticker (synthetic masters)."""
    if sm is None:
        return rows["exch_ticker"]
    tick, day = rows["exch_ticker"].fillna(""), rows["tx_date"]
    ent = sm.resolve_many("exch_ticker", tick, day) if (sm.df["id_type"] == "exch_ticker").any() \
        else pd.Series(None, index=rows.index, dtype=object)
    miss = ent.isna()
    if miss.any():
        ent[miss] = sm.resolve_many("ticker", tick[miss], day[miss])
    return ent.where(tick != "", None)


def congress_activity(panel, window_days: int = 30, weight: str = "count", asset_types=("ST",),
                      decision_time=close_time_utc) -> tuple[pd.DataFrame, dict]:
    """(net activity date × symbol, report). ``weight``: "count" (distinct members, buyers − sellers), "mid" or
    "low" (Σ signed amount-range midpoint or low end over the active windows)."""
    tx = panel.facts["congress"]
    rep = {"rows": int(len(tx))}
    d = tx[tx["type"].isin(list(SIGN))]
    rep["not_buy_or_sell"] = rep["rows"] - len(d)
    if asset_types:
        keep = d["asset_type"].isin(list(asset_types))
        rep["other_asset_types"] = int((~keep).sum())
        d = d[keep]
    d = d.assign(entity=resolve_entities(d, getattr(panel, "secmaster", None)).to_numpy())
    rep["eligible"] = int(len(d))
    rep["resolved"] = int(d["entity"].notna().sum())
    rep["resolution_rate"] = rep["resolved"] / rep["eligible"] if rep["eligible"] else float("nan")
    rep["unresolved_tickers"] = (d.loc[d["entity"].isna(), "exch_ticker"].fillna("(none)").value_counts()
                                 .head(10).to_dict())
    d = d.dropna(subset=["entity"])
    dates = pd.DatetimeIndex(panel.dates)
    dt = pd.DatetimeIndex([decision_time(x) for x in dates]).as_unit("ns")
    ents = sorted(d["entity"].unique())
    out = pd.DataFrame(0.0, index=dates, columns=ents)
    if d.empty:
        return to_symbols(out, panel), rep
    d = d.copy()
    d["s"] = dt.searchsorted(pd.DatetimeIndex(pd.to_datetime(d["available_at"], utc=True)).as_unit("ns"))
    avail_day = pd.to_datetime(d["available_at"], utc=True).dt.tz_convert(None).dt.normalize()
    d["e"] = dates.as_unit("ns").searchsorted(pd.DatetimeIndex(avail_day + pd.Timedelta(days=window_days))
                                              .as_unit("ns"), side="right")
    d = d[d["e"] > d["s"]]
    d["sign"] = d["type"].map(SIGN)
    n = len(dates)
    for ent, g in d.groupby("entity"):
        if weight == "count":
            acc = np.zeros(n)
            for (_m, sgn), gm in g.groupby(["member", "sign"]):  # one member's overlapping windows count once
                cov = _intervals_to_grid(gm["s"].to_numpy(), gm["e"].to_numpy(), np.ones(len(gm)), n)
                acc += sgn * (cov > 0)
            out[ent] = acc
        else:
            amt = (g["amount_low"] + g["amount_high"]) / 2 if weight == "mid" else g["amount_low"]
            out[ent] = _intervals_to_grid(g["s"].to_numpy(), g["e"].to_numpy(),
                                          (g["sign"] * amt.fillna(0)).to_numpy(), n)
    return to_symbols(out, panel), rep


def congress_net_buyers(panel, window_days: int = 30) -> pd.DataFrame:
    return congress_activity(panel, window_days)[0]
