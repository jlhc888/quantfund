"""SPEC-07 acceptance tests — golden vectors from *Options Pricing with Python*."""

import numpy as np
import pytest

from quantfund.options import OptionBook, OptionPosition, bsm, implied_vol, montecarlo, trees


def test_ac_07_1_1_book_vector_and_parity():
    # Book ch4 prints C=45.04/P=7.97 for these inputs, but those violate put-call parity
    # (C-P=37.07 vs S-Ke^-rT=31.60); textbook BSM gives the values below.
    assert bsm.price(273, 250, 1, 0.035, 0.28, kind="call") == pytest.approx(47.134, abs=1e-3)
    assert bsm.price(273, 250, 1, 0.035, 0.28, kind="put") == pytest.approx(15.535, abs=1e-3)
    assert abs(bsm.put_call_parity_residual(273, 250, 1, 0.035, 0.28)) < 1e-10
    assert abs(bsm.put_call_parity_residual(100, 105, 1, 0.05, 0.2, 0.01)) < 1e-10


def test_ac_07_1_1_atm_greeks_vector():
    a = dict(S=275, K=275, T=1, r=0.035, sigma=0.28)
    assert bsm.delta(**a, kind="call") == pytest.approx(0.6045, abs=1e-4)
    assert bsm.delta(**a, kind="put") == pytest.approx(-0.3955, abs=1e-4)
    assert bsm.gamma(**a) == pytest.approx(0.0050, abs=1e-4)
    assert bsm.vega(**a) == pytest.approx(105.92, abs=0.01)
    assert bsm.theta(**a, kind="call") == pytest.approx(-19.42, abs=0.01)
    assert bsm.theta(**a, kind="put") == pytest.approx(-10.13, abs=0.01)
    assert bsm.rho(**a, kind="call") == pytest.approx(131.18, abs=0.01)
    assert bsm.rho(**a, kind="put") == pytest.approx(-134.36, abs=0.01)


def test_ac_07_1_2_dividend_vector_incl_second_order():
    g = bsm.greeks(100, 105, 1, 0.05, 0.20, 0.01, "call")
    p = bsm.greeks(100, 105, 1, 0.05, 0.20, 0.01, "put")
    exp = {"price": 7.491693, "delta": 0.517151, "gamma": 0.019718, "vega": 39.435, "theta": -5.6375, "rho": 44.22,
           "vanna": 0.2838, "volga": -1.5909, "speed": -0.000252, "zomma": -0.0994}
    # charm & color: book's printed values have sign errors (see bsm docstrings); verified by finite differences
    h = 1e-5
    for kind, gg in (("call", g), ("put", p)):
        fd_charm = -(bsm.delta(100, 105, 1 + h, 0.05, 0.2, 0.01, kind) - bsm.delta(100, 105, 1 - h, 0.05, 0.2, 0.01, kind)) / (2 * h)
        assert gg["charm"] == pytest.approx(fd_charm, abs=1e-8)
    fd_color = -(bsm.gamma(100, 105, 1 + h, 0.05, 0.2, 0.01) - bsm.gamma(100, 105, 1 - h, 0.05, 0.2, 0.01)) / (2 * h)
    assert g["color"] == pytest.approx(fd_color, abs=1e-9) and abs(g["color"]) == pytest.approx(0.010357, abs=1e-6)
    for k, v in exp.items():
        assert g[k] == pytest.approx(v, abs=max(5e-4 * abs(v), 2e-6)), k
    assert p["price"] == pytest.approx(8.365799, abs=1e-6)
    assert p["delta"] == pytest.approx(-0.472899, abs=1e-6)
    assert p["theta"] == pytest.approx(-1.6336, abs=1e-3)
    assert p["rho"] == pytest.approx(-55.66, abs=0.01)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_ac_07_1_3_analytic_vs_finite_difference(kind):
    S, K, T, r, s, q = 100, 95, 0.75, 0.03, 0.25, 0.02
    f = lambda **kw: bsm.price(**({"S": S, "K": K, "T": T, "r": r, "sigma": s, "q": q} | kw), kind=kind)
    h = 0.01
    fd = {
        "delta": (f(S=S + h) - f(S=S - h)) / (2 * h),
        "gamma": (f(S=S + h) - 2 * f() + f(S=S - h)) / h**2,
        "vega": (f(sigma=s + 1e-4) - f(sigma=s - 1e-4)) / 2e-4,
        "theta": -(f(T=T + 1e-5) - f(T=T - 1e-5)) / 2e-5,
        "rho": (f(r=r + 1e-4) - f(r=r - 1e-4)) / 2e-4,
    }
    for k, v in fd.items():
        an = bsm.GREEKS[k](S, K, T, r, s, q, kind)
        assert an == pytest.approx(v, rel=1e-3, abs=1e-6), k


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.8])
@pytest.mark.parametrize("m", [0.8, 1.0, 1.2])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_ac_07_2_1_iv_roundtrip(sigma, m, kind):
    S, T, r = 100, 0.5, 0.03
    if (kind == "call" and m < 1) or (kind == "put" and m > 1):
        pytest.skip("spec: solve IV on OTM options only (ITM time value is numerically unidentifiable)")
    px = bsm.price(S, S * m, T, r, sigma, kind=kind)
    if px < 1e-8:
        pytest.skip("price below numerical precision")
    assert implied_vol(px, S, S * m, T, r, kind=kind) == pytest.approx(sigma, abs=1e-6)


def test_iv_book_vector_and_bounds():
    c = bsm.price(100, 100, 0.5, 0.03, 0.2)
    assert c == pytest.approx(6.37, abs=0.01)
    assert implied_vol(c, 100, 100, 0.5, 0.03) == pytest.approx(0.2, abs=1e-8)
    assert np.isnan(implied_vol(0.01, 120, 100, 0.5, 0.03))  # below intrinsic -> NaN


def test_ac_07_3_1_crr_convergence_and_american_put():
    bs = bsm.price(100, 105, 1, 0.05, 0.2)
    assert bs == pytest.approx(8.0214, abs=1e-4)
    assert trees.crr_price(100, 105, 1, 0.05, 0.2, steps=1000) == pytest.approx(bs, abs=0.005)
    am = trees.crr_price(100, 105, 1, 0.05, 0.2, kind="put", american=True, steps=1000)
    eu = trees.crr_price(100, 105, 1, 0.05, 0.2, kind="put", steps=1000)
    assert am == pytest.approx(8.74, abs=0.02) and eu == pytest.approx(7.90, abs=0.01) and am > eu
    assert trees.crr_price(100, 105, 1, 0.05, 0.2, american=True, steps=500) == pytest.approx(
        trees.crr_price(100, 105, 1, 0.05, 0.2, steps=500), abs=1e-10)  # no-dividend American call = European


def test_ac_07_4_mc_within_3se_and_antithetic_helps():
    bs = bsm.price(100, 105, 1, 0.05, 0.2)
    p, se = montecarlo.european_mc(100, 105, 1, 0.05, 0.2, n_paths=200_000, seed=1)
    assert abs(p - bs) < 3 * se
    _, se_plain = montecarlo.european_mc(100, 105, 1, 0.05, 0.2, n_paths=200_000, seed=1, antithetic=False)
    assert se < se_plain
    _, se_cv = montecarlo.european_mc(100, 105, 1, 0.05, 0.2, n_paths=200_000, seed=1, control_variate=True)
    assert se_cv < se


def test_exotics_sane():
    asian, _ = montecarlo.asian_arithmetic_mc(150, 155, 1, 0.01, 0.2, n_paths=40_000, seed=2)
    assert asian == pytest.approx(5.2243, abs=0.15)  # book vector
    assert asian < bsm.price(150, 155, 1, 0.01, 0.2)
    uo, _ = montecarlo.barrier_mc(150, 155, 1, 0.01, 0.2, 180, direction="up", n_paths=40_000, seed=3,
                                  continuity_correction=False)
    assert uo == pytest.approx(1.1065, abs=0.1)  # book vector (discrete monitoring)
    uo_c, _ = montecarlo.barrier_mc(150, 155, 1, 0.01, 0.2, 180, direction="up", n_paths=40_000, seed=3)
    assert uo_c > uo  # shifted barrier is further away


def test_ac_07_5_1_book_aggregation_and_hedge():
    b = OptionBook([OptionPosition("X", "call", 100, 0.5, 10), OptionPosition("X", "call", 100, 0.5, -10)])
    assert all(abs(v) < 1e-9 for v in b.greeks(100, 0.2, 0.03).values())
    b2 = OptionBook([OptionPosition("X", "call", 100, 0.5, 10)])
    d = bsm.delta(100, 100, 0.5, 0.03, 0.2)
    assert b2.delta_hedge_shares(100, 0.2, 0.03) == pytest.approx(-d * 1000)
    grid = b2.scenario_grid(100, 0.2, 0.03)
    assert grid.loc[0.0, 0] == pytest.approx(0) and grid.loc[0.1, 0] > 0 > grid.loc[-0.1, 0]
