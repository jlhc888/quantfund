"""Black-Scholes-Merton with continuous dividend yield q, and closed-form Greeks (SPEC-07 §07.1).

Units (stated explicitly, Options ch11): theta per YEAR, vega per 1.00 of vol, rho per 1.00 of rate.
Use ``scaled_greeks`` for desk conventions (theta/365, vega/100, rho/100).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

N, n = norm.cdf, norm.pdf


def _check(S, K, T, sigma):
    if np.any(np.asarray(S) <= 0) or np.any(np.asarray(K) <= 0):
        raise ValueError("S and K must be positive")
    if np.any(np.asarray(T) <= 0) or np.any(np.asarray(sigma) <= 0):
        raise ValueError("T and sigma must be positive")


def d1d2(S, K, T, r, sigma, q=0.0):
    _check(S, K, T, sigma)
    sq = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sq
    return d1, d1 - sq


def price(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * np.exp(-q * T) * N(d1) - K * np.exp(-r * T) * N(d2)
    return K * np.exp(-r * T) * N(-d2) - S * np.exp(-q * T) * N(-d1)


def delta(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, _ = d1d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * (N(d1) if kind == "call" else N(d1) - 1)


def gamma(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, _ = d1d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * n(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, _ = d1d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * n(d1) * np.sqrt(T)


def theta(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    common = -S * np.exp(-q * T) * n(d1) * sigma / (2 * np.sqrt(T))
    if kind == "call":
        return common - r * K * np.exp(-r * T) * N(d2) + q * S * np.exp(-q * T) * N(d1)
    return common + r * K * np.exp(-r * T) * N(-d2) - q * S * np.exp(-q * T) * N(-d1)


def rho(S, K, T, r, sigma, q=0.0, kind="call"):
    _, d2 = d1d2(S, K, T, r, sigma, q)
    if kind == "call":
        return K * T * np.exp(-r * T) * N(d2)
    return -K * T * np.exp(-r * T) * N(-d2)


def vanna(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    return -np.exp(-q * T) * n(d1) * d2 / sigma


def volga(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    return vega(S, K, T, r, sigma, q) * d1 * d2 / sigma


def charm(S, K, T, r, sigma, q=0.0, kind="call"):
    """Delta decay per year, dDelta/dt = -dDelta/dT. Verified by finite difference; the book's ch8 printed
    values (call -0.112426 / put -0.102525) carry a sign error on the dividend term."""
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    sq = sigma * np.sqrt(T)
    core = -np.exp(-q * T) * n(d1) * (2 * (r - q) * T - d2 * sq) / (2 * T * sq)
    if kind == "call":
        return core + q * np.exp(-q * T) * N(d1)
    return core - q * np.exp(-q * T) * N(-d1)


def speed(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, _ = d1d2(S, K, T, r, sigma, q)
    return -gamma(S, K, T, r, sigma, q) / S * (d1 / (sigma * np.sqrt(T)) + 1)


def zomma(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    return gamma(S, K, T, r, sigma, q) * (d1 * d2 - 1) / sigma


def color(S, K, T, r, sigma, q=0.0, kind="call"):
    """Gamma decay per year of calendar time, dGamma/dt = -dGamma/dT (same convention as theta and charm).

    Note: *Options Pricing with Python* ch8 prints the opposite sign (dGamma/dT); verified by finite difference.
    """
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    sq = sigma * np.sqrt(T)
    return np.exp(-q * T) * n(d1) / (2 * S * T * sq) * (2 * q * T + 1 + d1 * (2 * (r - q) * T - d2 * sq) / sq)


GREEKS = {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho, "vanna": vanna,
          "volga": volga, "charm": charm, "speed": speed, "zomma": zomma, "color": color}


def greeks(S, K, T, r, sigma, q=0.0, kind="call") -> dict:
    out = {"price": price(S, K, T, r, sigma, q, kind)}
    out.update({k: f(S, K, T, r, sigma, q, kind) for k, f in GREEKS.items()})
    return out


def scaled_greeks(S, K, T, r, sigma, q=0.0, kind="call") -> dict:
    g = greeks(S, K, T, r, sigma, q, kind)
    g["theta_per_day"] = g["theta"] / 365
    g["vega_per_point"] = g["vega"] / 100
    g["rho_per_pct"] = g["rho"] / 100
    return g


def put_call_parity_residual(S, K, T, r, sigma, q=0.0) -> float:
    return float(price(S, K, T, r, sigma, q, "call") - price(S, K, T, r, sigma, q, "put")
                 - (S * np.exp(-q * T) - K * np.exp(-r * T)))
