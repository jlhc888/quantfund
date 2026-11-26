"""Labels (SPEC-02 §02.7). LOOK-FORWARD BY CONSTRUCTION: use for training targets & evaluation only.

Never feed anything from this module into a signal. ``forward_open_returns`` matches the execution
convention (decide at close t, fill at open t+1) so labels and backtest P&L agree (ML4T ch7, ch16).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_returns(px: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    return px.shift(-h) / px - 1


def forward_open_returns(open_: pd.DataFrame, h: int = 1) -> pd.DataFrame:
    """Return earned by a position bought at open t+1 and sold at open t+1+h."""
    return open_.shift(-(1 + h)) / open_.shift(-1) - 1


def triple_barrier(
    close: pd.Series,
    daily_vol: pd.Series,
    h: int = 10,
    k_up: float = 1.0,
    k_dn: float = 1.0,
    zero_on_vertical: bool = False,
) -> pd.DataFrame:
    """Label each bar by the first barrier touched within h bars (López de Prado; ML4T ch7).

    Barriers at +/- k * sigma_t * sqrt(h) where sigma_t is a *past-only* daily vol. Same-bar double touch
    cannot happen with closes; ties resolve conservatively as a loss.
    """
    c = close.to_numpy(float)
    v = daily_vol.reindex(close.index).to_numpy(float)
    n = len(c)
    label = np.full(n, np.nan)
    t_end = np.full(n, -1, dtype=int)
    for i in range(n - 1):
        if not (np.isfinite(c[i]) and np.isfinite(v[i])):
            continue
        j_max = min(i + h, n - 1)
        up = c[i] * np.exp(k_up * v[i] * np.sqrt(h))
        dn = c[i] * np.exp(-k_dn * v[i] * np.sqrt(h))
        path = c[i + 1 : j_max + 1]
        hit_dn = np.where(path <= dn)[0]
        hit_up = np.where(path >= up)[0]
        fd = hit_dn[0] if len(hit_dn) else np.inf
        fu = hit_up[0] if len(hit_up) else np.inf
        if fd == np.inf and fu == np.inf:
            ret = c[j_max] / c[i] - 1
            label[i] = 0.0 if zero_on_vertical else np.sign(ret)
            t_end[i] = j_max
        elif fd <= fu:
            label[i], t_end[i] = -1.0, i + 1 + int(fd)
        else:
            label[i], t_end[i] = 1.0, i + 1 + int(fu)
    idx = close.index
    ends = pd.Series([idx[k] if k >= 0 else pd.NaT for k in t_end], index=idx)
    return pd.DataFrame({"label": label, "t_end": ends}, index=idx)


def uniqueness_weights(t_end: pd.Series) -> pd.Series:
    """Average uniqueness of overlapping labels (SPEC-11 §11.1).

    A label anchored at bar s with end bar e earns the returns of bars (s, e] — the anchor bar's
    return is already known at decision time — so concurrency is counted over (s, e], never [s, e].
    u_i = mean over (s_i, e_i] of 1 / c_t, where c_t = number of labels whose life contains bar t.
    Labels with e <= s have no life and get NaN.
    """
    idx = t_end.index
    pos = pd.Series(np.arange(len(idx)), index=idx)
    valid = t_end.dropna()
    start = pos[valid.index].to_numpy()
    end = pos.reindex(valid.values).to_numpy()
    conc = np.zeros(len(idx))
    for s, e in zip(start, end, strict=True):
        if e > s:
            conc[s + 1 : e + 1] += 1
    w = np.array([np.mean(1.0 / conc[s + 1 : e + 1]) if e > s else np.nan for s, e in zip(start, end, strict=True)])
    return pd.Series(w, index=valid.index).reindex(idx)


def effective_sample_size(t_end: pd.Series) -> float:
    """N_eff = sum of uniqueness weights (ML4T ch7)."""
    return float(uniqueness_weights(t_end).sum())
