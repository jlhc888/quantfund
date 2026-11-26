"""Characteristic-function models and pricers (SPEC-14 §14.3).

First principle: flat-vol BSM cannot price the smile. A stochastic-volatility model (Heston; Bates adds jumps)
calibrated to the surface prices anything smile- or path-dependent consistently. All models are expressed by the
characteristic function of X = ln(S_T / F) (forward-centred, so carry never enters), and priced by two independent
Fourier methods that must agree: Lewis (2001) contour integral and Fang-Oosterlee COS.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Protocol

import numpy as np
from scipy.integrate import quad
from scipy.optimize import differential_evolution, minimize


def _log1p(z: np.ndarray) -> np.ndarray:
    """Accurate complex log(1 + z): NumPy's complex log1p loses precision for tiny |z| (it matters as ξ → 0)."""
    z = np.asarray(z, complex)
    flat = z.reshape(-1)
    out = np.log(1 + flat)
    small = np.abs(flat) < 1e-4
    zs = flat[small]
    out[small] = zs - zs**2 / 2 + zs**3 / 3 - zs**4 / 4
    return out.reshape(z.shape)


class CFModel(Protocol):
    def cf(self, u: np.ndarray, T: float) -> np.ndarray: ...


def _jump(u, T, lam, mu_j, sigma_j):
    """Compensated log-normal jumps (Merton): martingale in the forward measure."""
    kbar = np.exp(mu_j + 0.5 * sigma_j**2) - 1
    return np.exp(T * lam * (np.exp(1j * u * mu_j - 0.5 * sigma_j**2 * u**2) - 1 - 1j * u * kbar))


@dataclass(frozen=True)
class BSM:
    sigma: float

    def cf(self, u, T):
        u = np.asarray(u, complex)
        return np.exp(-0.5 * self.sigma**2 * T * (1j * u + u**2))


@dataclass(frozen=True)
class Heston:
    """dv = κ(θ − v)dt + ξ√v dW₂, d⟨W₁,W₂⟩ = ρ dt. Albrecher et al. (2007) 'little trap' form (no branch cuts)."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def cf(self, u, T):
        u = np.asarray(u, complex)
        k, th, xi, rho, v0 = self.kappa, self.theta, self.xi, self.rho, self.v0
        b = k - rho * xi * 1j * u
        q = 1j * u + u**2
        d = np.sqrt(b**2 + xi**2 * q)
        bmd = -(xi**2) * q / (b + d)  # = b − d without cancellation as ξ → 0
        g = bmd / (b + d)
        e = np.exp(-d * T)
        C = k * th / xi**2 * (bmd * T - 2 * (_log1p(-g * e) - _log1p(-g)))
        D = -q / (b + d) * (1 - e) / (1 - g * e)  # = (b − d)/ξ² · (1 − e)/(1 − g e)
        return np.exp(C + D * v0)

    @property
    def feller_gap(self) -> float:
        """ξ² − 2κθ (> 0: variance can touch zero)."""
        return self.xi**2 - 2 * self.kappa * self.theta


@dataclass(frozen=True)
class Bates(Heston):
    lam: float = 0.0
    mu_j: float = 0.0
    sigma_j: float = 0.1

    def cf(self, u, T):
        return Heston.cf(self, u, T) * _jump(np.asarray(u, complex), T, self.lam, self.mu_j, self.sigma_j)


@dataclass(frozen=True)
class Merton:
    sigma: float
    lam: float = 0.0
    mu_j: float = 0.0
    sigma_j: float = 0.1

    def cf(self, u, T):
        u = np.asarray(u, complex)
        return BSM(self.sigma).cf(u, T) * _jump(u, T, self.lam, self.mu_j, self.sigma_j)


# ---------------------------------------------------------------- pricers
def price_lewis(model: CFModel, F: float, K: float, T: float, DF: float, kind: str = "call") -> float:
    """C = DF·[F − √(FK)/π ∫₀^∞ Re(e^{iu·ln(F/K)} φ(u − i/2)) / (u² + ¼) du]; put by parity."""
    x = np.log(F / K)

    def integrand(u):
        return float(np.real(np.exp(1j * u * x) * model.cf(u - 0.5j, T)) / (u * u + 0.25))

    integral, _ = quad(integrand, 0.0, np.inf, limit=500, epsabs=1e-13, epsrel=1e-12)
    call = DF * (F - np.sqrt(F * K) / np.pi * integral)
    return float(call if kind == "call" else call - DF * (F - K))


def _cumulants(model: CFModel, T: float, h: float = 1e-3) -> tuple[float, float]:
    """c1, c2 of X from finite differences of log φ at 0 (for the COS truncation range)."""
    lp = lambda u: np.log(model.cf(np.array([u], complex), T))[0]  # noqa: E731
    d1 = (lp(h) - lp(-h)) / (2 * h)
    d2 = (lp(h) - 2 * lp(0.0) + lp(-h)) / h**2
    return float(np.real(-1j * d1)), float(np.real(-d2))


def price_cos(model: CFModel, F: float, K, T: float, DF: float, kind: str = "call", N: int = 1024, L: float = 24.0):
    """Fang-Oosterlee COS, vectorised over strikes. Prices puts (bounded payoff), calls by parity. The truncation
    range [x + c1 ± L√c2] is shifted per strike; L = 24 and N = 1024 keep fat-tailed models (high vol-of-vol, short-
    dated jumps) within 1e-6 of the Lewis integral (the textbook L = 10, N = 256 misses by up to 6e-3)."""
    K = np.atleast_1d(np.asarray(K, float))
    c1, c2 = _cumulants(model, T)
    width = L * np.sqrt(max(c2, 1e-12))
    x = np.log(F / K)  # y = ln(S_T/K) = x + X, X = ln(S_T/F)
    a = (x + c1 - width)[:, None]  # truncation range for y, shifted per strike
    b = a + 2 * width
    k = np.arange(N)
    u = (k * np.pi / (2 * width))[None, :]  # same width for every strike -> same frequencies
    phi = model.cf(u[0], T)[None, :]
    # put payoff in y: K(1 − e^y)⁺ on [a, 0] (empty when the whole range is above the strike)
    d = np.minimum(0.0, b)
    c = np.minimum(a, d)
    chi = (np.cos(u * (d - a)) * np.exp(d) - np.cos(u * (c - a)) * np.exp(c)
           + u * np.sin(u * (d - a)) * np.exp(d) - u * np.sin(u * (c - a)) * np.exp(c)) / (1 + u**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(u == 0, d - c, (np.sin(u * (d - a)) - np.sin(u * (c - a))) / np.where(u == 0, 1, u))
    Vk = 2.0 / (b - a) * (psi - chi)
    terms = np.real(phi * np.exp(1j * u * (x[:, None] - a))) * Vk
    terms[:, 0] *= 0.5
    put = DF * K * terms.sum(axis=1)
    out = put if kind == "put" else put + DF * (F - K)
    return out if out.size > 1 else float(out[0])


# ---------------------------------------------------------------- calibration
@dataclass
class CalibrationResult:
    model: object
    rmse_iv: float
    success: bool
    n_quotes: int
    feller_gap: float | None = None
    history: dict = field(default_factory=dict)


BOUNDS = {
    "v0": (1e-4, 1.0), "kappa": (0.1, 10.0), "theta": (1e-4, 1.0), "xi": (0.01, 2.0), "rho": (-0.99, 0.5),
    "lam": (0.0, 3.0), "mu_j": (-0.5, 0.2), "sigma_j": (0.01, 0.5), "sigma": (0.01, 2.0),
}


def model_ivs(model, quotes) -> np.ndarray:
    """Black-76 IVs of the model's prices at each quote (grouped by maturity; COS vectorised over strikes)."""
    from quantfund.options.forward import implied_vol_fwd

    out = np.full(len(quotes), np.nan)
    for (T, F, DF), g in quotes.groupby(["T", "F", "DF"]):
        for kind in ("call", "put"):
            gg = g[g["kind"] == kind]
            if gg.empty:
                continue
            p = np.atleast_1d(price_cos(model, F, gg["strike"].to_numpy(), T, DF, kind))
            for idx, pi, Ki in zip(gg.index, p, gg["strike"].to_numpy(), strict=True):
                out[quotes.index.get_loc(idx)] = implied_vol_fwd(pi, F, Ki, T, DF, kind)
    return out


def calibrate(model_cls, quotes, weights=None, feller_penalty: float = 0.0, x0: dict | None = None,
              seed: int = 0, maxiter: int = 40, popsize: int = 12) -> CalibrationResult:
    """Fit to OTM quotes (columns: T, F, DF, strike, kind, mid, iv). Objective on IV residuals, linearised as
    (model price − market price) / market vega so each evaluation needs no root-finding; two stages: seeded
    differential evolution (global) then L-BFGS-B (local). ``feller_penalty`` > 0 discourages ξ² > 2κθ; it is OFF
    by default because equity surfaces usually imply a Feller violation and the penalty then biases every parameter
    (on a Heston chain with ξ² > 2κθ it moved ξ by 7% and ρ by 6%)."""
    from quantfund.options.forward import black76_vega

    q = quotes.reset_index(drop=True)
    names = [f.name for f in fields(model_cls)]
    bounds = [BOUNDS[n] for n in names]
    w = np.ones(len(q)) if weights is None else np.asarray(weights, float)
    vega = black76_vega(q["F"].to_numpy(), q["strike"].to_numpy(), q["T"].to_numpy(), q["DF"].to_numpy(),
                        q["iv"].to_numpy())
    groups = [(T, F, DF, kind, g.index.to_numpy(), g["strike"].to_numpy())
              for (T, F, DF, kind), g in q.groupby(["T", "F", "DF", "kind"])]
    mids = q["mid"].to_numpy()

    def resid(x):
        m = model_cls(**dict(zip(names, x, strict=True)))
        r = np.empty(len(q))
        for T, F, DF, kind, idx, Ks in groups:
            r[idx] = (np.atleast_1d(price_cos(m, F, Ks, T, DF, kind)) - mids[idx]) / np.maximum(vega[idx], 1e-8)
        return r, m

    def obj(x):
        r, m = resid(x)
        pen = feller_penalty * max(0.0, getattr(m, "feller_gap", 0.0)) ** 2 if hasattr(m, "feller_gap") else 0.0
        val = float(np.sum(w * r**2) / np.sum(w)) + pen
        return val if np.isfinite(val) else 1e6

    if x0 is None:
        de = differential_evolution(obj, bounds, seed=seed, maxiter=maxiter, popsize=popsize, tol=1e-10,
                                    polish=False)
        start = de.x
    else:
        start = np.array([x0[n] for n in names])
    loc = minimize(obj, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500, "ftol": 1e-14})
    best = loc.x if loc.fun <= obj(start) else start
    r, m = resid(best)
    return CalibrationResult(model=m, rmse_iv=float(np.sqrt(np.mean(r**2))), success=bool(loc.success),
                             n_quotes=len(q), feller_gap=getattr(m, "feller_gap", None),
                             history={"objective": float(obj(best))})


def with_params(model, **kw):
    return replace(model, **kw)
