"""Parity-implied forward and Black-76 (SPEC-14 §14.1).

First principle — carry is unknown, parity is not. For European options C − P = DF·(F − K) holds with no
assumption about dividends or borrow. A weighted regression of (C − P) on K over near-ATM strikes recovers
DF (minus the slope) and F (intercept / DF) from prices alone, which removes the main source of call/put implied
vol disagreement on single stocks. Quotes are then expressed in FORWARD space (Black-76) and only OTM options
are used: ITM prices carry almost no time value, so their IVs are numerically unidentifiable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from quantfund.options.iv import implied_vol


def black76_price(F, K, T, DF, sigma, kind="call"):
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    sq = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sq**2) / sq
    d2 = d1 - sq
    if kind == "call":
        return DF * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return DF * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def black76_vega(F, K, T, DF, sigma):
    sq = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sq**2) / sq
    return DF * F * norm.pdf(d1) * np.sqrt(T)


def implied_vol_fwd(price, F, K, T, DF, kind="call") -> float:
    """Black-76 implied vol, reusing the SPEC-07 BSM solver with S = F and q = r (so S·e^{(r−q)T} = F)."""
    r = -np.log(DF) / T
    return implied_vol(price, F, K, T, r, q=r, kind=kind)


def implied_forward(chain: pd.DataFrame, T: float, n_strikes: int = 8) -> tuple[float, float]:
    """chain columns: strike, call_bid, call_ask, put_bid, put_ask. WLS of (C_mid − P_mid) on K with weights
    1/(parity half-spread)² over the n strikes nearest the minimum |C − P|. Returns (F, DF)."""
    c = chain.dropna(subset=["call_bid", "call_ask", "put_bid", "put_ask"]).copy()
    c = c[(c["call_ask"] > c["call_bid"]) & (c["put_ask"] > c["put_bid"])]
    c["y"] = (c["call_bid"] + c["call_ask"]) / 2 - (c["put_bid"] + c["put_ask"]) / 2
    c["hs"] = (c["call_ask"] - c["call_bid"]) / 2 + (c["put_ask"] - c["put_bid"]) / 2
    centre = c["strike"].iloc[int(np.argmin(c["y"].abs().to_numpy()))]
    near = c.iloc[np.argsort((c["strike"] - centre).abs().to_numpy())[:n_strikes]]
    w = 1.0 / np.maximum(near["hs"].to_numpy(), 1e-8) ** 2
    X = np.column_stack([np.ones(len(near)), near["strike"].to_numpy()])
    sw = np.sqrt(w)
    (a, b), *_ = np.linalg.lstsq(X * sw[:, None], near["y"].to_numpy() * sw, rcond=None)
    DF = -b
    if not 0 < DF <= 1.5:
        raise ValueError(f"implausible discount factor {DF:.4f} from parity")
    return float(a / DF), float(DF)


def otm_quotes(chain: pd.DataFrame, F: float, T: float, DF: float) -> pd.DataFrame:
    """One OTM quote per strike in forward space: puts below F, calls at/above F. Adds k = ln(K/F), mid, iv,
    total variance w = iv²·T."""
    rows = []
    for r in chain.itertuples(index=False):
        kind = "call" if r.strike >= F else "put"
        bid, ask = (r.call_bid, r.call_ask) if kind == "call" else (r.put_bid, r.put_ask)
        if not (np.isfinite(bid) and np.isfinite(ask)) or bid <= 0 or ask <= bid:
            continue
        mid = (bid + ask) / 2
        iv = implied_vol_fwd(mid, F, r.strike, T, DF, kind)
        rows.append({"strike": r.strike, "kind": kind, "bid": bid, "ask": ask, "mid": mid, "k": np.log(r.strike / F),
                     "iv": iv, "w": iv**2 * T if np.isfinite(iv) else np.nan, "T": T, "F": F, "DF": DF})
    return pd.DataFrame(rows)


def synthetic_chain(F: float, T: float, DF: float, strikes, price_fn, spread: float = 0.02, noise: float = 0.0,
                    min_tick: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Bid/ask chain around model prices ``price_fn(K, kind) -> price`` (test bed for SPEC-14). ``spread`` is the
    relative half-spread (floored at one tick); ``noise`` perturbs mids relative to the half-spread."""
    rng = np.random.default_rng(seed)
    rows = []
    for K in strikes:
        row = {"strike": float(K)}
        for kind in ("call", "put"):
            p = float(price_fn(K, kind))
            hs = max(spread * p, min_tick)
            mid = p + noise * hs * rng.uniform(-1, 1)
            row[f"{kind}_bid"] = max(mid - hs, 0.0)
            row[f"{kind}_ask"] = mid + hs
        rows.append(row)
    return pd.DataFrame(rows)
