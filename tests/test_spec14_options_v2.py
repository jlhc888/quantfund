"""SPEC-14 options v2: parity forward, Black-76, arbitrage-free surface, CF pricing & calibration, model-free
variance, VRP causality, Greeks convention harness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantfund.features.options import vrp_feature
from quantfund.options import bsm
from quantfund.options.cf import BSM, Bates, Heston, Merton, calibrate, price_cos, price_lewis
from quantfund.options.forward import (
    black76_price,
    implied_forward,
    implied_vol_fwd,
    otm_quotes,
    synthetic_chain,
)
from quantfund.options.greeks_harness import all_ok, check_engine
from quantfund.options.montecarlo import european_mc, heston_mc
from quantfund.options.surface import (
    durrleman_g,
    essvi_surface,
    static_arbitrage_report,
    clean_chain,
)
from quantfund.options.trees import crr_price
from quantfund.options.variance import interpolate_30d, model_free_variance

H = Heston(v0=0.04, kappa=2.0, theta=0.05, xi=0.5, rho=-0.7)
MATS = (0.08, 0.25, 0.5, 1.0, 2.0)


def _heston_quotes(model=H, noise=0.3, spread=0.01):
    slices = {}
    for T in MATS:
        F, DF = 100 * np.exp(0.01 * T), np.exp(-0.03 * T)
        K = F * np.exp(np.linspace(-0.6, 0.4, 25) * np.sqrt(T))
        ch = synthetic_chain(F, T, DF, K, lambda k, kind, F=F, T=T, DF=DF: price_cos(model, F, k, T, DF, kind),
                             spread=spread, noise=noise, seed=int(T * 100))
        f, df = implied_forward(ch, T)
        slices[T] = otm_quotes(ch, f, T, df)
    return slices


# ------------------------------------------------------------------ 14.1
def test_ac_14_1_1_parity_forward_recovers_F_and_DF():
    F, T, DF = 103.2, 0.5, 0.985
    ch = synthetic_chain(F, T, DF, np.arange(60, 150, 2.5), lambda k, kind: black76_price(F, k, T, DF, 0.25, kind),
                         spread=0.01, noise=0.5, seed=1)
    f, df = implied_forward(ch, T)
    assert abs(f / F - 1) < 1e-4 and abs(df - DF) < 1e-4


def test_ac_14_1_2_call_put_ivs_agree_in_forward_space():
    F, T, DF = 103.2, 0.5, 0.985
    for K in (70.0, 100.0, 103.2, 140.0):
        c, p = black76_price(F, K, T, DF, 0.31, "call"), black76_price(F, K, T, DF, 0.31, "put")
        assert abs(implied_vol_fwd(c, F, K, T, DF, "call") - implied_vol_fwd(p, F, K, T, DF, "put")) < 1e-8


# ------------------------------------------------------------------ 14.2
@pytest.fixture(scope="module")
def heston_slices():
    return _heston_quotes()


def test_ac_14_2_1_and_3_surface_is_arbitrage_free(heston_slices):
    s = essvi_surface(heston_slices)
    rep = static_arbitrage_report(s, np.linspace(-1.5, 1.5, 61), np.linspace(0.02, 3.0, 40))
    assert rep["passed"], rep
    assert s.rmse_iv < 0.01  # a single-ρ SSVI fits a Heston surface to well under one vol point
    for T in s.T:  # AC-14.2.3: Durrleman g ≥ 0 at every fitted slice
        assert durrleman_g(lambda k, T=T: s.w(k, T), np.linspace(-2, 2, 201)).min() >= 0


def test_ac_14_2_2_outliers_removed_and_fit_improves(heston_slices):
    q = pd.concat(heston_slices.values(), ignore_index=True)
    bad = q.groupby("T").apply(lambda g: g.index[len(g) // 3], include_groups=False).to_numpy()
    dirty = q.copy()
    dirty.loc[bad, "iv"] *= 1.35
    dirty.loc[bad, "w"] = dirty.loc[bad, "iv"] ** 2 * dirty.loc[bad, "T"]
    dirty.loc[dirty.index[0], "bid"] = 0.0  # also one failing quote sanity
    baseline = {i for _, i in clean_chain(q).attrs["dropped"]}  # wide deep-OTM quotes fail sanity even when clean
    cleaned = clean_chain(dirty)
    dropped = {i for _, i in cleaned.attrs["dropped"]}
    assert set(bad) <= dropped and dirty.index[0] in dropped
    assert dropped - baseline - set(bad) <= {dirty.index[0]}  # surgical: no false positives beyond the plants
    fit_dirty = essvi_surface({T: g for T, g in dirty.groupby("T")})
    fit_clean = essvi_surface({T: g for T, g in cleaned.groupby("T")})
    assert fit_clean.rmse_iv < fit_dirty.rmse_iv


# ------------------------------------------------------------------ 14.3
def test_ac_14_3_1_heston_small_volvol_is_bsm():
    h = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=1e-6, rho=-0.5)
    for K in (60.0, 100.0, 150.0):
        ref = black76_price(100.0, K, 0.75, 0.97, 0.2, "call")
        assert abs(price_lewis(h, 100.0, K, 0.75, 0.97) - ref) < 1e-6
        assert abs(price_cos(h, 100.0, K, 0.75, 0.97) - ref) < 1e-6


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_ac_14_3_2_lewis_and_cos_agree():
    Ks = np.array([50, 60, 80, 95, 100, 105, 120, 150, 200.0])
    for m in (H, Bates(0.04, 1.5, 0.06, 0.6, -0.7, lam=0.5, mu_j=-0.1, sigma_j=0.15), Merton(0.2, 0.8, -0.05, 0.1)):
        for T in (0.02, 0.1, 0.5, 2.0, 5.0):
            lew = np.array([price_lewis(m, 100.0, K, T, 0.97) for K in Ks])
            assert np.abs(price_cos(m, 100.0, Ks, T, 0.97) - lew).max() < 1e-6, (m, T)


def test_ac_14_3_3_merton_without_jumps_is_bsm():
    for K in (70.0, 100.0, 130.0):
        for kind in ("call", "put"):
            ref = black76_price(100.0, K, 1.3, 0.95, 0.22, kind)
            assert abs(price_cos(Merton(0.22, lam=0.0), 100.0, K, 1.3, 0.95, kind) - ref) < 1e-10
            assert abs(price_cos(BSM(0.22), 100.0, K, 1.3, 0.95, kind) - ref) < 1e-10


def test_ac_14_3_4_calibration_recovers_heston_parameters():
    q = pd.concat(_heston_quotes(noise=0.0).values(), ignore_index=True)
    res = calibrate(Heston, q, seed=0)  # Feller penalty off: the true model violates Feller (ξ² > 2κθ)
    for name in ("v0", "theta", "xi", "rho"):
        assert abs(getattr(res.model, name) / getattr(H, name) - 1) < 0.05, (name, res.model)
    assert abs(res.model.kappa / H.kappa - 1) < 0.20
    assert res.rmse_iv < 0.002


def test_ac_14_3_5_monte_carlo_agrees_with_cf():
    for K in (80.0, 100.0, 120.0):
        p, se = heston_mc(H, 100.0, K, 1.0, 0.97, "call", n_paths=200_000, n_steps=200)
        assert abs(p - price_cos(H, 100.0, K, 1.0, 0.97, "call")) < 3 * se


# ------------------------------------------------------------------ 14.4
def test_ac_14_4_1_model_free_variance_flat_vol():
    for T in (30 / 365, 60 / 365):
        F, DF, s = 100.0, np.exp(-0.03 * T), 0.25
        ch = synthetic_chain(F, T, DF, np.arange(20, 300, 0.5),
                             lambda k, kind: black76_price(F, k, T, DF, s, kind), spread=0.0, min_tick=0.0)
        r = model_free_variance(ch, T, DF)
        assert abs(r["variance"] / s**2 - 1) < 0.01
    assert interpolate_30d(23 / 365, 0.04, 37 / 365, 0.05) == pytest.approx(
        (0.04 * 23 + (0.05 * 37 - 0.04 * 23) * (30 - 23) / 14) / 30)


def test_ac_14_4_2_vrp_feature_is_causal():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=1200)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.05, (1200, 6)), axis=0) * 0.1)
    rets = pd.DataFrame(rng.standard_normal((1200, 6)) * vol, index=idx, columns=list("ABCDEF"))
    iv = (rets.rolling(21).std() * np.sqrt(252) * 1.15).bfill()
    full = vrp_feature(iv, rets)
    for t in (idx[700], idx[900], idx[1150]):
        cut = vrp_feature(iv.loc[:t], rets.loc[:t])
        pd.testing.assert_frame_equal(cut, full.loc[:t])
    assert full.iloc[600:].notna().mean().mean() > 0.9


# ------------------------------------------------------------------ 14.5 Greeks harness
ARGS = dict(S=100.0, K=105.0, T=0.75, r=0.04, sigma=0.27, q=0.015)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_ac_14_5_1_every_engine_matches_finite_differences(kind):
    ref = bsm.greeks(**ARGS, kind=kind)
    rows = check_engine("bsm", lambda S, K, T, r, v, q: bsm.price(S, K, T, r, v, q, kind), ref, **ARGS)

    def cf_price(S, K, T, r, v, q):
        return price_cos(BSM(v), S * np.exp((r - q) * T), K, T, np.exp(-r * T), kind)

    rows += check_engine("cf", cf_price, ref, **ARGS, rtol=2e-3, atol=5e-4)
    first = ("delta", "gamma", "vega", "theta", "rho")
    rows += check_engine("crr", lambda S, K, T, r, v, q: crr_price(S, K, T, r, v, q, kind, steps=4000), ref,
                         **ARGS, which=first, rtol=1e-2, atol=2e-2, hs=1.0, ht=1e-2)
    rows += check_engine("mc", lambda S, K, T, r, v, q: european_mc(S, K, T, r, v, q, kind, n_paths=400_000,
                                                                    seed=7)[0],
                         ref, **ARGS, which=("delta", "vega", "rho"), rtol=1e-2, atol=5e-2, hs=0.5, hv=1e-2, hr=1e-2)
    bad = [r for r in rows if not r["ok"]]
    assert all_ok(rows), bad
