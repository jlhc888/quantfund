"""Monte Carlo pricing under GBM with antithetic & control variates (SPEC-07 §07.4; Options ch6, ch9).

Always report a standard error. A discretely monitored barrier is not a continuous one: the
Broadie-Glasserman shift B*exp(±0.5826*sigma*sqrt(dt)) corrects for it.
"""

from __future__ import annotations

import numpy as np

from quantfund.options import bsm

BG_BETA = 0.5826


def gbm_paths(S, T, r, sigma, q=0.0, n_paths=50_000, n_steps=252, seed=0, antithetic=True):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    half = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal((half, n_steps))
    if antithetic:
        Z = np.vstack([Z, -Z])
    incr = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    return S * np.exp(np.cumsum(incr, axis=1))


def _result(disc_payoff, antithetic):
    if antithetic:
        h = len(disc_payoff) // 2
        pairs = 0.5 * (disc_payoff[:h] + disc_payoff[h : 2 * h])
        return float(pairs.mean()), float(pairs.std(ddof=1) / np.sqrt(h))
    return float(disc_payoff.mean()), float(disc_payoff.std(ddof=1) / np.sqrt(len(disc_payoff)))


def european_mc(S, K, T, r, sigma, q=0.0, kind="call", n_paths=100_000, seed=0, antithetic=True,
                control_variate=False):
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal(half)
    if antithetic:
        Z = np.concatenate([Z, -Z])
    ST = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    pay = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    disc = np.exp(-r * T) * pay
    if control_variate:  # control: discounted terminal stock, known mean S*exp(-qT)
        X = np.exp(-r * T) * ST
        b = np.cov(disc, X)[0, 1] / X.var(ddof=1)
        disc = disc - b * (X - S * np.exp(-q * T))
    return _result(disc, antithetic)


def asian_arithmetic_mc(S, K, T, r, sigma, q=0.0, kind="call", n_paths=50_000, n_steps=252, seed=0):
    P = gbm_paths(S, T, r, sigma, q, n_paths, n_steps, seed)
    A = P.mean(axis=1)
    pay = np.maximum(A - K, 0) if kind == "call" else np.maximum(K - A, 0)
    return _result(np.exp(-r * T) * pay, True)


def barrier_mc(S, K, T, r, sigma, barrier, q=0.0, kind="call", direction="up", n_paths=50_000,
               n_steps=252, seed=0, continuity_correction=True):
    """Knock-out barrier option."""
    dt = T / n_steps
    B = barrier
    if continuity_correction:
        B = barrier * np.exp((BG_BETA if direction == "up" else -BG_BETA) * sigma * np.sqrt(dt))
    P = gbm_paths(S, T, r, sigma, q, n_paths, n_steps, seed)
    alive = (P < B).all(axis=1) if direction == "up" else (P > B).all(axis=1)
    ST = P[:, -1]
    pay = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    return _result(np.exp(-r * T) * pay * alive, True)


def bs_reference(S, K, T, r, sigma, q=0.0, kind="call"):
    return float(bsm.price(S, K, T, r, sigma, q, kind))


def heston_mc(model, F: float, K: float, T: float, DF: float, kind: str = "call", n_paths: int = 100_000,
              n_steps: int = 200, seed: int = 0) -> tuple[float, float]:
    """Heston by full-truncation Euler (Lord, Koekkoek & van Dijk 2010) on ln F_t: v⁺ = max(v, 0) in both drift and
    diffusion. Antithetic normals. Returns (price, standard error) — SPEC-14 AC-14.3.5 compares with the CF price."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    half = n_paths // 2
    x = np.zeros(2 * half)
    v = np.full(2 * half, model.v0)
    c = np.sqrt(1 - model.rho**2)
    for _ in range(n_steps):
        z1 = rng.standard_normal(half)
        z2 = rng.standard_normal(half)
        z1, z2 = np.r_[z1, -z1], np.r_[z2, -z2]
        vp = np.maximum(v, 0.0)
        sv = np.sqrt(vp * dt)
        x += -0.5 * vp * dt + sv * z1
        v += model.kappa * (model.theta - vp) * dt + model.xi * sv * (model.rho * z1 + c * z2)
    ST = F * np.exp(x)
    pay = np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)
    pair = DF * (pay[:half] + pay[half:]) / 2
    return float(pair.mean()), float(pair.std(ddof=1) / np.sqrt(half))
