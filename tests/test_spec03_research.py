"""SPEC-03 acceptance tests."""

import numpy as np
import pandas as pd
import pytest

from quantfund.research import forensics, ic, stats
from quantfund.research.cv import PurgedKFold, PurgedWalkForward, WalkForwardConfig
from quantfund.research.ledger import Ledger, Trial


def _rand(T=300, N=30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=T)
    return pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=[f"S{i}" for i in range(N)])


def test_ac_03_1_1_ic_perfect_and_noise():
    f = _rand()
    assert np.allclose(ic.ic_series(f, f).dropna(), 1.0)
    noise = ic.ic_series(_rand(seed=1), f)
    se = noise.std() / np.sqrt(noise.count())
    assert abs(noise.mean()) < 3 * se
    s = ic.ic_summary(ic.ic_series(f + 0.5 * _rand(seed=2), f))
    assert s["mean"] > 0.5 and s["t_hac"] > 10


def test_quantile_returns_monotone_for_true_signal():
    f = _rand()
    q = ic.quantile_returns(f + 0.3 * _rand(seed=3), f, q=5)
    assert q["monotonicity"] == pytest.approx(1.0)
    assert q["spread"].mean() > 0


def test_ac_03_2_walk_forward_purge_and_order():
    cfg = WalkForwardConfig(train_min=100, test_size=50, label_horizon=10)
    splits = list(PurgedWalkForward(cfg).split(400))
    assert len(splits) > 3
    prev_end = -1
    for tr, te in splits:
        assert tr.max() + cfg.label_horizon < te.min()  # AC-03.2.1
        assert te.min() > prev_end  # AC-03.2.2
        prev_end = te.max()
    rolling = list(PurgedWalkForward(WalkForwardConfig(100, 50, 10, expanding=False)).split(400))
    assert all(len(tr) == 100 for tr, _ in rolling)


def test_ac_03_2_3_purged_kfold():
    for tr, te in PurgedKFold(5, label_horizon=7, embargo=3).split(200):
        a, b = te.min(), te.max()
        assert not np.any((tr >= a - 7) & (tr <= b + 3))


def test_ac_03_3_1_psr_half_at_benchmark():
    rng = np.random.default_rng(0)
    r = 0.001 + 0.01 * rng.standard_normal(1000)
    sr = r.mean() / r.std(ddof=1)
    assert stats.probabilistic_sharpe(r, sr) == pytest.approx(0.5, abs=1e-9)


def test_ac_03_3_2_dsr_below_psr():
    rng = np.random.default_rng(1)
    r = 0.0008 + 0.01 * rng.standard_normal(1500)
    assert stats.deflated_sharpe(r, 50) < stats.probabilistic_sharpe(r, 0.0)
    assert stats.expected_max_sharpe(100, 1.0) > stats.expected_max_sharpe(10, 1.0) > 0


def test_ac_03_3_3_bh_superset_of_holm():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert np.all(stats.benjamini_hochberg(p, 0.05) >= stats.holm(p, 0.05))
    assert stats.holm(p, 0.05).sum() >= 1


def test_ac_03_3_4_bootstrap_ci_covers_zero_for_noise():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-01-01", periods=750)
    a = pd.Series(0.01 * rng.standard_normal(750), idx)
    b = pd.Series(0.01 * rng.standard_normal(750), idx)
    res = stats.sharpe_diff_bootstrap(a, b, n_boot=400, block=10, seed=0)
    assert res["lo"] < 0 < res["hi"]


def test_min_track_record_and_sharpe_se():
    rng = np.random.default_rng(3)
    r = 0.0006 + 0.01 * rng.standard_normal(2000)
    assert stats.min_track_record_length(r) > 100
    assert stats.sharpe_se(0.05, 1000) == pytest.approx(np.sqrt((1 + 0.25 * 0.05**2 * 2) / 999), rel=1e-6)


def test_ac_03_4_1_ledger_persistence(tmp_path):
    p = tmp_path / "ledger.jsonl"
    Ledger(p).record(Trial("mom", "h1", {"a": 1}, {"sharpe": 0.5}))
    Ledger(p).record(Trial("mom", "h2", {"a": 2}, {"sharpe": 0.6}))
    Ledger(p).record(Trial("rev", "h3", {"a": 3}, {"sharpe": 0.1}))
    L = Ledger(p)
    assert L.n_trials("mom") == 2 and L.n_trials("rev") == 1
    assert L.trials("mom")[0]["config_hash"] != L.trials("mom")[1]["config_hash"]


def test_forensics_flags_too_good_backtest():
    idx = pd.bdate_range("2015-01-01", periods=252 * 5)
    rng = np.random.default_rng(0)
    r = pd.Series(0.002 + 0.003 * rng.standard_normal(len(idx)), idx)  # Sharpe ~10
    names = {f.name for f in forensics.red_flags(r)}
    assert {"sharpe_high", "mdd_too_small"} <= names
    plain = pd.Series(0.0002 + 0.01 * rng.standard_normal(len(idx)), idx)
    assert "sharpe_high" not in {f.name for f in forensics.red_flags(plain)}


def test_lint_detects_fullsample_standardisation():
    x = _rand(T=500, N=3)
    z = (x - x.mean()) / x.std()
    assert forensics.lint_signal(z) == list(z.columns)


def test_ic_decay_uses_execution_convention_no_lookahead():
    """Regression: a score built from day t's open->close move must show ~0 IC under next-open decay."""
    rng = np.random.default_rng(5)
    T, N = 400, 30
    idx = pd.bdate_range("2020-01-01", periods=T)
    e = 0.01 * rng.standard_normal((T, N))  # intraday move, known at close t
    g = 0.003 * rng.standard_normal((T, N))  # overnight gap
    logo = np.cumsum(e + g, axis=0) - e  # open_t = close_{t-1} * exp(g_t)
    o = pd.DataFrame(np.exp(logo), idx, [f"S{i}" for i in range(N)])
    score = pd.DataFrame(e, idx, o.columns)
    assert abs(ic.ic_decay(score, o, (1, 5), "next_open")).max() < 0.03
    leaky = o.shift(-1) / o - 1  # the old measurement: open_t -> open_t+1 contains e_t
    assert ic.ic_series(score, leaky).mean() > 0.3
