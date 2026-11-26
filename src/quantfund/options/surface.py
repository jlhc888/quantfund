"""Implied-volatility surface: raw SVI slices, an arbitrage-free SSVI surface, static-arbitrage report, and a
two-pass quote cleaner (SPEC-14 §14.2; Gatheral & Jacquier 2014).

First principle — a surface must be arbitrage-free BEFORE it is used: otherwise local vol, Greeks and risk all
inherit nonsense. In total-variance space w(k, T) = σ²(k, T)·T with k = ln(K/F):
  * calendar: ∂w/∂T ≥ 0 at every k;
  * butterfly: Durrleman's g(k) = (1 − k w'/(2w))² − (w'²/4)(1/w + 1/4) + w''/2 ≥ 0 (a non-negative density).
SSVI  w(k, θ) = θ/2 · (1 + ρφk + √((φk + ρ)² + 1 − ρ²)),  φ(θ) = η / (θ^γ (1 + θ)^{1−γ})  (power law)
is free of both by construction when θ_T is non-decreasing, γ ∈ (0, ½] and η(1 + |ρ|) ≤ 2 — the fit is
parametrised so these hold exactly (θ as cumulative positive increments, η through a bounded transform).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        k = np.asarray(k, float)
        return self.a + self.b * (self.rho * (k - self.m) + np.sqrt((k - self.m) ** 2 + self.sigma**2))


def svi_slice(k: np.ndarray, w: np.ndarray, weights=None) -> SVIParams:
    """Raw SVI least squares on total variance with b ≥ 0, |ρ| < 1, σ > 0 and min w = a + bσ√(1−ρ²) ≥ 0."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    wt = np.ones_like(w) if weights is None else np.sqrt(np.asarray(weights, float))

    def res(x):
        p = SVIParams(*x)
        floor = p.a + p.b * p.sigma * np.sqrt(1 - p.rho**2)
        return np.r_[wt * (p.w(k) - w), 1e3 * min(floor, 0.0)]

    x0 = [max(w.min() * 0.5, 1e-6), 0.1, -0.3, 0.0, 0.1]
    r = least_squares(res, x0, bounds=([-1.0, 0.0, -0.999, -1.0, 1e-4], [1.0, 5.0, 0.999, 1.0, 2.0]))
    return SVIParams(*r.x)


@dataclass
class SSVISurface:
    T: np.ndarray  # fitted maturities (ascending)
    theta: np.ndarray  # ATM total variance at each maturity (non-decreasing)
    rho: float
    eta: float
    gamma: float
    rmse_iv: float = float("nan")

    def phi(self, theta):
        theta = np.maximum(np.asarray(theta, float), 1e-12)
        return self.eta / (theta**self.gamma * (1 + theta) ** (1 - self.gamma))

    def theta_at(self, T):
        """θ linear in T through (0, 0) and the fitted points; beyond the last maturity, extended at the last
        non-negative slope (keeps ∂θ/∂T ≥ 0)."""
        T = np.asarray(T, float)
        Ts, th = np.r_[0.0, self.T], np.r_[0.0, self.theta]
        slope = max((th[-1] - th[-2]) / (Ts[-1] - Ts[-2]), 0.0)
        return np.where(T <= Ts[-1], np.interp(T, Ts, th), th[-1] + slope * (T - Ts[-1]))

    def w(self, k, T):
        th = self.theta_at(T)
        p = self.phi(th)
        k = np.asarray(k, float)
        return th / 2 * (1 + self.rho * p * k + np.sqrt((p * k + self.rho) ** 2 + 1 - self.rho**2))

    def iv(self, k, T):
        return np.sqrt(self.w(k, T) / np.asarray(T, float))


def _ssvi_unpack(x, n):
    rho = np.tanh(x[0])
    eta = 2.0 / (1 + abs(rho)) / (1 + np.exp(-x[1]))  # in (0, 2/(1+|ρ|)): butterfly sufficient condition
    gamma = 0.01 + 0.49 / (1 + np.exp(-x[2]))  # in (0.01, 0.5)
    theta = np.cumsum(np.exp(x[3: 3 + n]))  # strictly increasing: no calendar arbitrage
    return rho, eta, gamma, theta


def essvi_surface(slices: dict[float, pd.DataFrame]) -> SSVISurface:
    """Fit an arbitrage-free SSVI surface to OTM quotes per maturity (columns k, w or iv). The correlation ρ is
    global (the SSVI special case of eSSVI): it keeps the no-arbitrage conditions exact and simple."""
    Ts = np.array(sorted(slices))
    data = []
    atm = []
    for T in Ts:
        d = slices[T].dropna(subset=["k"]).copy()
        if "w" not in d:
            d["w"] = d["iv"] ** 2 * T
        d = d[np.isfinite(d["w"])]
        data.append((T, d["k"].to_numpy(), d["w"].to_numpy()))
        atm.append(float(svi_slice(d["k"], d["w"]).w(0.0)))
    atm = np.maximum.accumulate(np.maximum(np.array(atm), 1e-6))
    inc = np.diff(np.r_[0.0, atm])
    inc = np.maximum(inc, 1e-6)
    x0 = np.r_[np.arctanh(-0.4), 0.0, 0.0, np.log(inc)]

    def res(x):
        rho, eta, gamma, theta = _ssvi_unpack(x, len(Ts))
        out = []
        for (T, k, w), th in zip(data, theta, strict=True):
            p = eta / (th**gamma * (1 + th) ** (1 - gamma))
            wm = th / 2 * (1 + rho * p * k + np.sqrt((p * k + rho) ** 2 + 1 - rho**2))
            out.append((np.sqrt(np.maximum(wm, 1e-12) / T) - np.sqrt(np.maximum(w, 1e-12) / T)))  # IV residuals
        return np.concatenate(out)

    r = least_squares(res, x0, method="trf", max_nfev=5000)
    rho, eta, gamma, theta = _ssvi_unpack(r.x, len(Ts))
    return SSVISurface(T=Ts, theta=theta, rho=float(rho), eta=float(eta), gamma=float(gamma),
                       rmse_iv=float(np.sqrt(np.mean(r.fun**2))))


def durrleman_g(wfun, k, h: float = 1e-4) -> np.ndarray:
    k = np.asarray(k, float)
    w = wfun(k)
    w1 = (wfun(k + h) - wfun(k - h)) / (2 * h)
    w2 = (wfun(k + h) - 2 * w + wfun(k - h)) / h**2
    return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2


def static_arbitrage_report(surface, k_grid, T_grid, tol: float = 1e-10) -> dict:
    """Calendar (∂w/∂T ≥ 0 between consecutive grid maturities) and butterfly (g ≥ 0 on every grid slice)."""
    k_grid, T_grid = np.asarray(k_grid, float), np.sort(np.asarray(T_grid, float))
    W = np.array([surface.w(k_grid, T) for T in T_grid])
    cal = np.diff(W, axis=0)
    G = np.array([durrleman_g(lambda kk, T=T: surface.w(kk, T), k_grid) for T in T_grid])
    return {"calendar_ok": bool((cal >= -tol).all()), "calendar_min": float(cal.min()) if cal.size else 0.0,
            "butterfly_ok": bool((G >= -tol).all()), "butterfly_min_g": float(G.min()),
            "passed": bool((cal >= -tol).all() and (G >= -tol).all()), "n_points": int(W.size)}


def clean_chain(quotes: pd.DataFrame, max_rel_spread: float = 0.5, z: float = 5.0, min_abs: float = 0.01
                ) -> pd.DataFrame:
    """Two passes per maturity. (1) quote sanity: bid > 0, ask > bid, spread ≤ ``max_rel_spread``·mid, a finite
    IV; (2) residual vs a first SVI fit: drop IV residuals beyond max(z·robust σ, ``min_abs``). Returns the kept
    quotes; dropped ones are reported in ``.attrs['dropped']``."""
    q = quotes.copy()
    sane = (q["bid"] > 0) & (q["ask"] > q["bid"]) & ((q["ask"] - q["bid"]) <= max_rel_spread * q["mid"]) \
        & np.isfinite(q["iv"])
    dropped = [("sanity", i) for i in q.index[~sane]]
    q = q[sane]
    keep = []
    for T, g in q.groupby("T"):
        if len(g) < 6:
            keep.append(g)
            continue
        p = svi_slice(g["k"], g["iv"] ** 2 * T)
        resid = g["iv"] - np.sqrt(np.maximum(p.w(g["k"]), 1e-12) / T)
        mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        bad = (resid - np.median(resid)).abs() > max(z * mad, min_abs)
        dropped += [("residual", i) for i in g.index[bad]]
        keep.append(g[~bad])
    out = pd.concat(keep) if keep else q.iloc[:0]
    out.attrs["dropped"] = dropped
    return out
