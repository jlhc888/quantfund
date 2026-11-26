"""Synthetic regime-switching market (SPEC-01 §01.5).

Why synthetic data?  Tests must be deterministic and offline, and a *planted* signal lets us check that a
correct causal pipeline finds a real edge while a look-ahead bug would find a much bigger fake one
(ML4T ch5: synthetic data is for robustness assessment, not prediction).

Reproduces the stylised facts that matter (Cont 2001): fat tails (Student-t shocks), volatility clustering
(GARCH(1,1) idiosyncratic variance + Markov market regimes), leverage-like stress regimes with negative drift
and higher cross-asset correlation, weak return autocorrelation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantfund.core.calendar import business_sessions, close_time_utc
from quantfund.data.panel import Panel


@dataclass(frozen=True)
class SyntheticConfig:
    n_assets: int = 40
    start: str = "2012-01-01"
    end: str = "2023-12-31"
    seed: int = 7
    # market regimes: (annual drift, annual vol), stay probabilities
    calm: tuple[float, float] = (0.09, 0.12)
    stress: tuple[float, float] = (-0.25, 0.35)
    p_stay_calm: float = 0.992
    p_stay_stress: float = 0.97
    # idiosyncratic GARCH(1,1)
    idio_vol_range: tuple[float, float] = (0.15, 0.40)
    garch_alpha: float = 0.08
    garch_beta: float = 0.90
    t_df: float = 5.0
    # planted, persistent cross-sectional alpha (observable only through past returns)
    alpha_phi: float = 0.995
    alpha_kappa: float = 0.0004  # daily return per 1 sd of latent alpha
    # corporate events
    split_prob: float = 0.0004  # per asset per day
    n_delist: int = 3
    n_late_listing: int = 3
    overnight_share: float = 0.4
    benchmark_symbol: str = "BENCH"
    # reference data (SPEC-09 §09.3) — drawn from an independent RNG so prices are unchanged by these settings
    n_sectors: int = 5
    n_reclassified: int = 2  # assets that move sector once, mid-sample (PIT classification tests)
    sector_vol: float = 0.0  # annual vol of sector factor returns; 0 keeps the price path identical


def generate_panel(cfg: SyntheticConfig = SyntheticConfig()) -> Panel:
    rng = np.random.default_rng(cfg.seed)
    dates = business_sessions(cfg.start, cfg.end)
    T, N = len(dates), cfg.n_assets
    syms = [f"S{i:03d}" for i in range(N)]

    # ---- market regime chain and factor returns
    regime = np.zeros(T, dtype=int)
    for t in range(1, T):
        stay = cfg.p_stay_calm if regime[t - 1] == 0 else cfg.p_stay_stress
        regime[t] = regime[t - 1] if rng.random() < stay else 1 - regime[t - 1]
    mu = np.where(regime == 0, cfg.calm[0], cfg.stress[0]) / 252
    sig = np.where(regime == 0, cfg.calm[1], cfg.stress[1]) / np.sqrt(252)
    t_scale = np.sqrt((cfg.t_df - 2) / cfg.t_df)
    f = mu + sig * rng.standard_t(cfg.t_df, T) * t_scale

    # ---- idiosyncratic GARCH and latent alpha
    beta = rng.uniform(0.5, 1.5, N)
    v_target = (rng.uniform(*cfg.idio_vol_range, N) ** 2) / 252
    omega = v_target * (1 - cfg.garch_alpha - cfg.garch_beta)
    h = v_target.copy()
    eps_prev = np.zeros(N)
    a = rng.standard_normal(N)
    a_sd = np.sqrt(1 - cfg.alpha_phi**2)
    r = np.empty((T, N))
    A = np.empty((T, N))  # latent alpha in force on day t (known at the close of t-1); ground truth only
    for t in range(T):
        A[t] = a
        h = omega + cfg.garch_alpha * eps_prev**2 + cfg.garch_beta * h
        z = rng.standard_t(cfg.t_df, N) * t_scale
        eps = np.sqrt(h) * z
        r[t] = beta * f[t] + eps + cfg.alpha_kappa * a  # alpha known at t-1 drives return at t
        eps_prev = eps
        a = cfg.alpha_phi * a + a_sd * rng.standard_normal(N)

    # ---- sectors (independent RNG: default settings leave the price path byte-identical)
    rng2 = np.random.default_rng(cfg.seed + 10_007)
    sector = np.tile(rng2.integers(0, max(cfg.n_sectors, 1), N), (T, 1))  # T x N sector id at each date
    recl = rng2.choice(N, size=min(cfg.n_reclassified, N), replace=False) if cfg.n_sectors > 1 else []
    recl_at = {}
    for j in recl:
        t0 = int(rng2.integers(T // 3, 2 * T // 3))
        sector[t0:, j] = (sector[0, j] + 1 + int(rng2.integers(0, cfg.n_sectors - 1))) % cfg.n_sectors
        recl_at[int(j)] = t0
    if cfg.sector_vol > 0:
        g = rng2.standard_normal((T, cfg.n_sectors)) * cfg.sector_vol / np.sqrt(252)
        r = r + np.take_along_axis(g, sector, axis=1)

    # ---- prices: split each day's log return into overnight and intraday parts
    logp = np.log(rng.uniform(20, 200, N)) + np.cumsum(r, axis=0)
    p = np.exp(logp)  # economic (total-return) price path
    on = cfg.overnight_share * r
    close_econ = p
    open_econ = np.exp(logp - (r - on))  # = prev close * exp(on)
    open_econ[0] = close_econ[0] / np.exp(r[0] - on[0])
    daily_sd = np.sqrt(v_target + (beta**2) * (sig[:, None] ** 2))
    rng_hi = np.abs(rng.standard_normal((T, N))) * daily_sd * 0.6
    rng_lo = np.abs(rng.standard_normal((T, N))) * daily_sd * 0.6
    high_econ = np.maximum(open_econ, close_econ) * np.exp(rng_hi)
    low_econ = np.minimum(open_econ, close_econ) * np.exp(-rng_lo)

    # ---- splits: raw price = economic / cumulative split ratio; adj_factor = cum ratio
    split = rng.random((T, N)) < cfg.split_prob
    ratio = np.where(split, rng.choice([2.0, 3.0], size=(T, N)), 1.0)
    cum = np.cumprod(ratio, axis=0)  # shares multiplier since start
    adj = cum  # raw * adj = economic
    dv = np.exp(rng.normal(np.log(rng.uniform(5e6, 2e8, N)), 0.35, (T, N)))  # dollar volume

    frames = []
    alive = np.ones((T, N), dtype=bool)
    # late listings and delistings (survivorship tests)
    late = rng.choice(N, size=min(cfg.n_late_listing, N), replace=False)
    for j in late:
        alive[: rng.integers(T // 5, T // 2), j] = False
    remaining = [j for j in range(N) if j not in set(late)]
    for j in rng.choice(remaining, size=min(cfg.n_delist, len(remaining)), replace=False):
        alive[rng.integers(T // 2, T - 60):, j] = False

    avail = pd.DatetimeIndex([close_time_utc(d) for d in dates])
    for j, s in enumerate(syms):
        m = alive[:, j]
        raw = lambda x: x[m, j] / adj[m, j]
        c = raw(close_econ)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates[m],
                    "symbol": s,
                    "open": raw(open_econ),
                    "high": raw(high_econ),
                    "low": raw(low_econ),
                    "close": c,
                    "volume": dv[m, j] / c,
                    "adj_factor": adj[m, j],
                    "available_at": avail[m],
                }
            )
        )
    # benchmark: pure market factor, no splits
    bp = 100 * np.exp(np.cumsum(f))
    bo = bp / np.exp(f - cfg.overnight_share * f)
    frames.append(
        pd.DataFrame(
            {
                "date": dates,
                "symbol": cfg.benchmark_symbol,
                "open": bo,
                "high": np.maximum(bo, bp) * 1.002,
                "low": np.minimum(bo, bp) * 0.998,
                "close": bp,
                "volume": 5e9 / bp,
                "adj_factor": 1.0,
                "available_at": avail,
            }
        )
    )
    panel = Panel(pd.concat(frames, ignore_index=True))
    panel.regimes = pd.Series(regime, index=dates, name="regime")  # ground truth for diagnostics
    panel.secmaster, panel.reference = _reference(cfg, dates, syms, alive, sector, adj, close_econ, rng2)
    panel.truth = {"beta": pd.Series(beta, index=syms), "sector": pd.DataFrame(sector, index=dates, columns=syms),
                   "reclassified_at": {syms[j]: dates[t] for j, t in recl_at.items()},
                   "alpha": pd.DataFrame(A, index=dates, columns=syms)}
    return panel


def _reference(cfg: SyntheticConfig, dates, syms, alive, sector, adj, close_econ, rng):
    """Security master (entity Ennn <-> ticker Snnn over its listed life) and PIT reference data (sector with
    reclassifications, shares outstanding that change on splits). ``pit_quality='synthetic'``."""
    from quantfund.data.reference import ReferenceData
    from quantfund.data.secmaster import SecurityMaster

    sm, ref = [], []
    for j, s in enumerate(syms):
        live = np.flatnonzero(alive[:, j])
        if not len(live):
            continue
        a, b = live[0], live[-1]
        ent = f"E{j:03d}"
        end = dates[b + 1] if b + 1 < len(dates) else None
        sm.append((ent, "ticker", s, dates[a], end, "synthetic"))
        sm.append((ent, "cik", str(100000 + j), dates[a], end, "synthetic"))
        sm.append((ent, "cusip", f"SYN{j:05d}0", dates[a], end, "synthetic"))
        shares0 = rng.uniform(5e7, 2e9) / close_econ[a, j] * 50
        for field, series in (("sector", sector[:, j]), ("shares_out", np.round(shares0 * adj[:, j]))):
            seg = np.r_[a, a + 1 + np.flatnonzero(np.diff(series[a: b + 1]) != 0)]
            for k, t0 in enumerate(seg):
                t1 = seg[k + 1] if k + 1 < len(seg) else None
                val = f"SEC{int(series[t0])}" if field == "sector" else float(series[t0])
                ref.append((ent, field, val, dates[t0], dates[t1] if t1 is not None else end,
                            close_time_utc(dates[t0]), "synthetic", "synthetic"))
    sm.append(("EBENCH", "ticker", cfg.benchmark_symbol, dates[0], None, "synthetic"))
    smdf = pd.DataFrame(sm, columns=["entity", "id_type", "id_value", "valid_from", "valid_to", "source"])
    refdf = pd.DataFrame(ref, columns=["entity", "field", "value", "valid_from", "valid_to", "available_at", "source",
                                       "pit_quality"])
    return SecurityMaster(smdf), ReferenceData(refdf)
