"""Exposure levers: gross, net, net beta, concentration (SPEC-05 §05.7; Bernut ch8)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def exposures(weights: pd.Series, betas: pd.Series | None = None, sectors: pd.Series | None = None) -> dict:
    w = weights.dropna()
    w = w[w != 0]
    out = {
        "gross": float(w.abs().sum()),
        "net": float(w.sum()),
        "n_long": int((w > 0).sum()),
        "n_short": int((w < 0).sum()),
        "hhi": float((w**2).sum()),
    }
    out["effective_n"] = 1 / out["hhi"] if out["hhi"] > 0 else 0.0
    aw = w.abs()
    out["largest_smallest_ratio"] = float(aw.max() / aw.min()) if len(aw) else np.nan
    if betas is not None:
        out["net_beta"] = float((w * betas.reindex(w.index).fillna(1.0)).sum())
    if sectors is not None:
        out["sector_net"] = w.groupby(sectors.reindex(w.index).fillna("NA")).sum().to_dict()
    return out


def rolling_beta(r: pd.DataFrame, r_m: pd.Series, window: int = 252) -> pd.DataFrame:
    cov = r.rolling(window, min_periods=window // 2).cov(r_m)
    var = r_m.rolling(window, min_periods=window // 2).var()
    return cov.div(var, axis=0)
