"""SPEC-02 acceptance tests, including the generic FEAT-CAUSAL property for every feature."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_gbm

from quantfund.features import fracdiff, momentum, regimes, relative, transforms, volatility
from quantfund.labels import effective_sample_size, forward_open_returns, triple_barrier, uniqueness_weights


def _ohlc(panel):
    return panel.ohlcv(adjusted=True)


FEATURES = {
    "rolling_z": lambda o: transforms.rolling_zscore(o["close"], 21),
    "expanding_z": lambda o: transforms.expanding_zscore(o["close"]),
    "cs_rank": lambda o: transforms.cs_rank(o["close"].pct_change(5)),
    "ewma_vol": lambda o: transforms.ewma_vol(np.log(o["close"]).diff()),
    "parkinson": lambda o: volatility.parkinson(o["high"], o["low"]),
    "garman_klass": lambda o: volatility.garman_klass(o["open"], o["high"], o["low"], o["close"]),
    "yang_zhang": lambda o: volatility.yang_zhang(o["open"], o["high"], o["low"], o["close"]),
    "atr": lambda o: volatility.atr(o["high"], o["low"], o["close"]),
    "mom": lambda o: momentum.momentum(o["close"], 126, 21),
    "vs_mom": lambda o: momentum.vol_scaled_momentum(o["close"], 126, 21),
    "reversal": lambda o: momentum.reversal_z(o["close"]),
    "dist_high": lambda o: momentum.distance_to_high(o["close"]),
    "breakout": lambda o: regimes.breakout(o["high"], o["low"], 20),
    "turtle": lambda o: regimes.turtle(o["high"], o["low"]),
    "ma_x": lambda o: regimes.ma_crossover(o["close"], kind="ema"),
    "floor_ceiling": lambda o: regimes.floor_ceiling(o["close"], o["high"], o["low"], 5),
    "regime_score": lambda o: regimes.regime_score(o),
}


@pytest.mark.parametrize("name", sorted(FEATURES))
def test_feat_causal_subset_recompute_equals_full(panel, name):
    """FEAT-CAUSAL: f(X)[t] == f(X[:t])[t] — Hands-On App. B lookahead audit."""
    o = {k: v.iloc[:400, :6] for k, v in _ohlc(panel).items()}
    full = FEATURES[name](o)
    for cut in (250, 333, 399):
        sub = FEATURES[name]({k: v.iloc[: cut + 1] for k, v in o.items()})
        a, b = full.iloc[cut], sub.iloc[cut]
        pd.testing.assert_series_equal(a, b, check_names=False, rtol=1e-9, atol=1e-12)


def test_ac_02_2_1_vol_estimators_recover_sigma():
    rng = np.random.default_rng(2)
    n_days, steps = 2000, 100
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    # one continuous GBM path sampled `steps` times per day; open = previous close (no gaps)
    logp = np.log(100) + np.cumsum(0.25 / np.sqrt(252 * steps) * rng.standard_normal(n_days * steps)).reshape(n_days, steps)
    first = np.r_[np.log(100), logp[:-1, -1]]
    day = np.column_stack([first, logp])
    opn, close = pd.Series(np.exp(day[:, 0]), idx), pd.Series(np.exp(day[:, -1]), idx)
    hi, lo = pd.Series(np.exp(day.max(1)), idx), pd.Series(np.exp(day.min(1)), idx)
    df = lambda s: s.to_frame("x")
    est = {
        "c2c": volatility.close_to_close(df(close), 252),
        "pk": volatility.parkinson(df(hi), df(lo), 252),
        "gk": volatility.garman_klass(df(opn), df(hi), df(lo), df(close), 252),
        "yz": volatility.yang_zhang(df(opn), df(hi), df(lo), df(close), 252),
    }
    for k, v in est.items():
        m = float(v["x"].dropna().median())
        # range estimators are biased low under discrete sampling (50 steps); allow 15%
        assert abs(m - 0.25) / 0.25 < 0.15, (k, m)


def test_ac_02_4_1_regimes_trend_direction():
    idx = pd.bdate_range("2020-01-01", periods=300)
    up = pd.DataFrame({"x": np.linspace(10, 50, 300)}, index=idx)
    for px, sign in ((up, 1), (up.iloc[::-1].set_axis(idx), -1)):
        o = {"open": px, "high": px * 1.01, "low": px * 0.99, "close": px}
        assert regimes.breakout(o["high"], o["low"], 20).iloc[-1, 0] == sign
        assert regimes.turtle(o["high"], o["low"]).iloc[-1, 0] == sign
        assert regimes.ma_crossover(o["close"]).iloc[-1, 0] == sign
        assert np.sign(regimes.regime_score(o).iloc[-1, 0]) == sign


def test_floor_ceiling_flips_on_swing_structure():
    idx = pd.bdate_range("2020-01-01", periods=240)
    t = np.arange(240)
    # rising zig-zag then falling zig-zag
    base = np.where(t < 120, t * 0.2, 24 - (t - 120) * 0.2)
    px = pd.DataFrame({"x": 50 + base + 2 * np.sin(t / 4)}, index=idx)
    fc = regimes.floor_ceiling(px, px * 1.002, px * 0.998, window=3)
    assert fc.iloc[100, 0] == 1 and fc.iloc[-1, 0] == -1


def test_ac_02_5_1_relative_of_benchmark_is_constant():
    b = make_gbm(300, seed=3)
    rel = relative.relative_price(pd.DataFrame({"x": b}), b)
    assert np.allclose(rel["x"], b.iloc[0])
    # FX: local price 2x fund price at fx=2 local per fund unit
    rel_fx = relative.relative_price(pd.DataFrame({"x": 2 * b}), b, fx=2.0)
    assert np.allclose(rel_fx["x"], b.iloc[0])


def test_ac_02_6_1_fracdiff_limits():
    x = make_gbm(300, seed=4)
    assert np.allclose(fracdiff.fracdiff(x, 0.0).dropna(), x)
    d1 = fracdiff.fracdiff(x, 1.0).dropna()
    assert np.allclose(d1, x.diff().dropna().loc[d1.index])
    assert 0.0 <= fracdiff.min_d_stationary(np.log(x)) <= 1.0


def _ends(idx, h):
    n = len(idx)
    return pd.Series([idx[i + h] if i + h < n else pd.NaT for i in range(n)], index=idx)


def test_ac_02_7_2_one_day_labels_are_unique():
    """Regression for defect D1: consecutive 1-day labels do not overlap (life = (s, s+1])."""
    idx = pd.bdate_range("2021-01-01", periods=50)
    w = uniqueness_weights(_ends(idx, 1)).dropna()
    assert np.allclose(w, 1.0) and len(w) == 49
    assert effective_sample_size(_ends(idx, 1)) == pytest.approx(49.0)


def test_ac_02_7_3_fixed_horizon_mean_weight():
    idx = pd.bdate_range("2021-01-01", periods=300)
    for h in (2, 5, 21):
        w = uniqueness_weights(_ends(idx, h))
        assert abs(w.iloc[50:200].mean() - 1 / h) / (1 / h) < 0.01


def test_ac_02_7_4_back_to_back_labels():
    idx = pd.bdate_range("2021-01-01", periods=40)
    starts = idx[::5][:-1]
    ends = pd.Series(idx[5::5][: len(starts)], index=starts).reindex(idx)
    w = uniqueness_weights(ends).dropna()
    assert np.allclose(w, 1.0) and len(w) == len(starts)


def test_triple_barrier_labels_and_timing():
    idx = pd.bdate_range("2021-01-01", periods=30)
    c = pd.Series(np.r_[np.full(10, 100.0), np.linspace(100, 130, 20)], index=idx)
    lab = triple_barrier(c, pd.Series(0.01, index=idx), h=5)
    assert lab["label"].iloc[12] == 1
    assert (lab["t_end"].dropna() > lab["t_end"].dropna().index).all()


def test_forward_open_returns_alignment():
    idx = pd.bdate_range("2021-01-01", periods=6)
    o = pd.DataFrame({"x": [1, 2, 4, 8, 16, 32.0]}, index=idx)
    f = forward_open_returns(o, 1)
    assert f.iloc[0, 0] == 4 / 2 - 1  # decide at close of day 0, buy open day 1, sell open day 2
