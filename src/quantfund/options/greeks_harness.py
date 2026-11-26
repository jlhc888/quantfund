"""Greeks convention harness (SPEC-14 §14.5): one convention table, every engine checked against central finite
differences of its own price in that convention.

Convention: S-derivatives per 1.00 of spot; vega/volga/vanna per 1.00 of vol; rho per 1.00 of rate;
theta, charm and color per calendar YEAR as d/dt = −d/dT (so a long option's theta is negative).
The SPEC-07 errata (charm's dividend-term sign, color's d/dT sign in the book) are closed: the analytic BSM
Greeks here match finite differences in this convention.
"""

from __future__ import annotations

from collections.abc import Callable

CONVENTIONS = {
    "delta": "dV/dS", "gamma": "d²V/dS²", "vega": "dV/dσ per 1.00", "theta": "dV/dt = −dV/dT per year",
    "rho": "dV/dr per 1.00", "vanna": "d²V/dS dσ", "volga": "d²V/dσ²", "charm": "dΔ/dt = −dΔ/dT per year",
    "speed": "d³V/dS³", "zomma": "dΓ/dσ", "color": "dΓ/dt = −dΓ/dT per year",
}

PriceFn = Callable[[float, float, float, float, float, float], float]  # (S, K, T, r, sigma, q) -> price


def fd_greeks(price: PriceFn, S, K, T, r, sigma, q=0.0, hs=None, hv=1e-4, ht=1e-5, hr=1e-5,
              which=tuple(CONVENTIONS)) -> dict:
    hs = hs or S * 1e-3
    P = lambda s=S, t=T, rr=r, v=sigma: price(s, K, t, rr, v, q)  # noqa: E731

    def delta(s=S, t=T, v=sigma):
        return (P(s + hs, t, r, v) - P(s - hs, t, r, v)) / (2 * hs)

    def gamma(s=S, t=T, v=sigma):
        return (P(s + hs, t, r, v) - 2 * P(s, t, r, v) + P(s - hs, t, r, v)) / hs**2

    out = {}
    calc = {
        "delta": lambda: delta(),
        "gamma": lambda: gamma(),
        "vega": lambda: (P(v=sigma + hv) - P(v=sigma - hv)) / (2 * hv),
        "theta": lambda: -(P(t=T + ht) - P(t=T - ht)) / (2 * ht),
        "rho": lambda: (P(rr=r + hr) - P(rr=r - hr)) / (2 * hr),
        "vanna": lambda: (delta(v=sigma + hv) - delta(v=sigma - hv)) / (2 * hv),
        "volga": lambda: (P(v=sigma + hv) - 2 * P() + P(v=sigma - hv)) / hv**2,
        "charm": lambda: -(delta(t=T + ht) - delta(t=T - ht)) / (2 * ht),
        "speed": lambda: (gamma(s=S + hs) - gamma(s=S - hs)) / (2 * hs),
        "zomma": lambda: (gamma(v=sigma + hv) - gamma(v=sigma - hv)) / (2 * hv),
        "color": lambda: -(gamma(t=T + ht) - gamma(t=T - ht)) / (2 * ht),
    }
    for g in which:
        out[g] = float(calc[g]())
    return out


def check_engine(name: str, price: PriceFn, reference: dict, S, K, T, r, sigma, q=0.0, rtol: float = 1e-3,
                 atol: float = 1e-4, which=None, **fd_kw) -> list[dict]:
    """Compare finite-difference Greeks of ``price`` with ``reference`` (analytic, in the convention above)."""
    which = which or tuple(g for g in CONVENTIONS if g in reference)
    fd = fd_greeks(price, S, K, T, r, sigma, q, which=which, **fd_kw)
    rows = []
    for g in which:
        ref, got = float(reference[g]), fd[g]
        ok = abs(got - ref) <= atol + rtol * abs(ref)
        rows.append({"engine": name, "greek": g, "reference": ref, "fd": got, "ok": bool(ok),
                     "convention": CONVENTIONS[g]})
    return rows


def all_ok(rows) -> bool:
    return all(r["ok"] for r in rows)


__all__ = ["CONVENTIONS", "all_ok", "check_engine", "fd_greeks"]
