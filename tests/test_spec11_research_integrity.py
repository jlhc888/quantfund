"""SPEC-11 acceptance tests: triage v2, leak linter, selection-bias suite, hash-chained ledger, holdout lock,
artifact lineage."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from quantfund.core.persist import CorruptStateError
from quantfund.devtools.leaklint import leaklint, lint_source
from quantfund.labels import forward_open_returns
from quantfund.research import ic
from quantfund.research.ledger import Ledger, Trial
from quantfund.research.lifecycle import CandidateSet, Lifecycle, LifecycleError, Prereg, Stage
from quantfund.research.lineage import ArtifactSpec, ArtifactStore, StaleArtifact
from quantfund.research.selection import effective_trials, hansen_spa, pbo_cscv, sharpe_se, whites_reality_check
from quantfund.research.stats import deflated_sharpe


def _noise(T=1500, N=30, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.standard_normal((T, N)), pd.bdate_range("2012-01-02", periods=T), [f"S{i}" for i in range(N)])


# ------------------------------------------------------------------ §11.2 triage
def test_ac_11_2_1_duplicate_factor_is_not_unique():
    f, g = _noise(seed=1), _noise(seed=2)
    u = ic.factor_uniqueness(f, {"same": f + 1e-9 * g, "other": g})
    assert u["same"] > 0.99 and u["other"] < 0.1


def test_ac_11_2_2_leaked_feature_trips_both_tripwires(big_panel):
    opn = big_panel.field("open", adjusted=True)
    fwd = forward_open_returns(opn, 21)
    rng = np.random.default_rng(0)
    leak = fwd + fwd.std().mean() * pd.DataFrame(rng.standard_normal(fwd.shape), fwd.index, fwd.columns)
    dec = ic.ic_decay(leak, opn, (1, 5, 21, 63))
    names = {f.name for f in ic.ic_tripwires(dec, ic.ic_series(leak, fwd).mean())}
    assert {"ic_implausible", "non_decaying_ic"} <= names


def test_ac_11_2_3_naive_t_overstates_with_autocorrelated_ic():
    rng = np.random.default_rng(3)
    x = np.zeros(2000)
    for i in range(1, 2000):
        x[i] = 0.8 * x[i - 1] + 0.05 * rng.standard_normal()
    s = ic.ic_summary(pd.Series(0.02 + x), horizon=20)
    assert s["hac_inflation"] > 2


def test_ac_11_2_4_noise_is_almost_never_alive():
    """Revised: with four verdicts, TRAIN_ONLY and REVERSED each fire ~5% on noise by design; the property that
    matters is the false ALIVE rate (both halves above their null p95 ≈ 0.25%)."""
    verdicts = [ic.ic_triage(_noise(800, 25, s), _noise(800, 25, 1000 + s), horizon=1, n_controls=25, seed=s)["verdict"]
                for s in range(40)]
    assert verdicts.count("ALIVE") <= 2
    assert verdicts.count("NOISE") >= 28


def test_ac_11_2_5_planted_signal_is_alive(big_panel):
    from quantfund.signals import get_strategy

    s = get_strategy("momentum_12_1")(big_panel, {})
    fwd = forward_open_returns(big_panel.field("open", adjusted=True), 5)
    assert ic.ic_triage(s, fwd, horizon=5, n_controls=30)["verdict"] == "ALIVE"


def test_capacity_estimate_scales_with_adv():
    idx = pd.bdate_range("2020-01-01", periods=4)
    w = pd.DataFrame({"A": [0.1, np.nan, 0.2, np.nan]}, idx)
    adv = pd.DataFrame({"A": [1e6] * 4}, idx)
    assert ic.capacity_estimate(w, adv, 0.05) == pytest.approx(0.05 * 1e6 / 0.1)
    assert ic.capacity_estimate(w, adv * 10, 0.05) == pytest.approx(10 * 0.05 * 1e6 / 0.1)


# ------------------------------------------------------------------ §11.3 linter
FIXTURE = {
    "QL001": "y = x.shift(-1)",
    "QL002": "y = x.rolling(5, center=True).mean()",
    "QL003": "y = x.bfill()",
    "QL004": "m = model.fit(X, y)",
    "QL005": "z = a.merge(b)",
    "QL006": "fwd_ret = px.pct_change(5)",
    "QL007": "z = x - x.mean()",
}


@pytest.mark.parametrize("rule", sorted(FIXTURE))
def test_ac_11_3_1_each_rule_fires_exactly_once(rule):
    found = lint_source(FIXTURE[rule] + "\n", "research/scratch.py")
    assert [f.rule for f in found] == [rule]
    assert lint_source(FIXTURE[rule] + f"  # leaklint: allow {rule} reviewed\n", "research/scratch.py") == []


def test_linter_scopes_labels_and_split_aware_modules():
    assert lint_source("y = x.shift(-1)\nfwd = px.pct_change(5)\n", "labels/__init__.py") == []
    assert lint_source("m.fit(X, y)\n", "models/linear.py") == []


def test_linter_reads_notebook_code_cells(tmp_path):
    nb = {"cells": [{"cell_type": "markdown", "source": ["x.shift(-1)"]},
                    {"cell_type": "code", "source": ["df['y'] = df.close.shift(-5)\n"]}]}
    (tmp_path / "nb.ipynb").write_text(json.dumps(nb))
    assert [f.rule for f in leaklint([tmp_path])] == ["QL001"]


def test_ac_11_3_2_our_source_is_clean():
    errors = [f for f in leaklint(["src/quantfund"]) if f.severity == "ERROR"]
    assert errors == [], "\n".join(map(str, errors))


# ------------------------------------------------------------------ §11.4 selection bias
def test_ac_11_4_1_effective_trials():
    x = _noise(1000, 1, 5)
    assert effective_trials(pd.concat([x[c] for c in x.columns] * 10, axis=1, ignore_index=True)) == pytest.approx(1.0)
    assert abs(effective_trials(_noise(1000, 20, 6)) - 20) / 20 < 0.10
    assert effective_trials(_noise(1000, 20, 6), "marchenko_pastur") >= 1


def test_dsr_with_effective_k_is_less_harsh_for_correlated_variants():
    rng = np.random.default_rng(7)
    base = 0.0006 + 0.01 * rng.standard_normal(1500)
    R = pd.DataFrame({i: base + 0.001 * rng.standard_normal(1500) for i in range(20)})  # 20 near-identical variants
    k = effective_trials(R)
    assert k < 3
    assert deflated_sharpe(R[0], k) > deflated_sharpe(R[0], 20)


def test_ac_11_4_2_pbo_null_and_planted():
    """Revised: PBO is unbiased under the null on AVERAGE (single datasets vary, sd ≈ 0.15)."""
    v = [pbo_cscv(0.01 * _noise(600, 100, s), max_combinations=300, seed=s)["pbo"] for s in range(12)]
    assert abs(np.mean(v) - 0.5) < 0.1
    X = 0.01 * _noise(1000, 200, 99)
    X["S0"] += 0.003
    assert pbo_cscv(X)["pbo"] < 0.1


def test_ac_11_4_3_reality_check_p_roughly_uniform_under_null():
    ps = []
    for s in range(60):
        R = 0.01 * _noise(250, 5, 500 + s)
        ps.append(whites_reality_check(R, pd.Series(0.0, R.index), block=5, n_boot=200, seed=s)["p_value"])
    assert sps.kstest(ps, "uniform").pvalue > 0.01
    R = 0.01 * _noise(500, 10, 1)
    R["S3"] += 0.004
    assert whites_reality_check(R, pd.Series(0.0, R.index), n_boot=500)["p_value"] < 0.05
    assert hansen_spa(R, pd.Series(0.0, R.index), n_boot=500)["p_value"] < 0.05


def test_ac_11_4_4_autocorrelated_sharpe_se_is_larger():
    rng = np.random.default_rng(2)
    x = np.zeros(3000)
    for i in range(1, 3000):
        x[i] = 0.3 * x[i - 1] + 0.01 * rng.standard_normal()
    assert sharpe_se(x + 0.0005, True) > sharpe_se(x + 0.0005, False)


# ------------------------------------------------------------------ ledger (hash chain + returns)
def _trial(fam="f", **kw):
    base = dict(family=fam, hypothesis="h", config={"params": {"lookback": 252}, "costs": {"c": 1}},
                metrics={"sharpe": 0.5}, eval_window=("2015-01-01", "2019-12-31"))
    return Trial(**(base | kw))


def test_ledger_is_hash_chained_and_stores_returns(tmp_path):
    L = Ledger(tmp_path / "ledger.jsonl")
    r = 0.01 * _noise(300, 1, 1)["S0"]
    tid = L.record(_trial(), returns=r)
    pd.testing.assert_series_equal(L.returns(tid), r.rename("r"), check_freq=False, check_names=False)
    L.record(_trial(), returns=r * 0.5)
    assert L.returns_matrix("f").shape == (300, 2) and L.cohort_report("f")["raw_k"] == 2
    lines = L.path.read_text().splitlines()
    rec = json.loads(lines[0])
    rec["payload"]["metrics"]["sharpe"] = 9.9  # someone improves history
    lines[0] = json.dumps(rec, sort_keys=True)
    L.path.write_text("\n".join(lines) + "\n")
    with pytest.raises(CorruptStateError):
        Ledger(L.path).trials()


# ------------------------------------------------------------------ §11.5/11.6 lifecycle
@pytest.fixture()
def lab(tmp_path):
    pre = Prereg(family="fam", hypothesis="h", mechanism="m", dev_window=(date(2012, 1, 1), date(2019, 12, 31)),
                 holdout_window=(date(2020, 1, 1), date(2021, 12, 31)), candidate_grid={"lookback": [126, 252]})
    L = Ledger(tmp_path / "ledger.jsonl")
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    ids = []
    for i, (lb, mu) in enumerate([(126, 0.0002), (252, 0.0008)]):
        t = _trial("fam", config={"params": {"lookback": lb}, "costs": {"c": 1}}, prereg_hash=pre.hash(),
                   metrics={"sharpe": 0.3 + i}, data_hash="D", config_hash=f"C{i}")
        ids.append(L.record(t, returns=pd.Series(mu + 0.01 * rng.standard_normal(1000), idx)))
    lc = Lifecycle(tmp_path / "lc", L, code_rev=lambda: "rev1", dirty=lambda: False)
    return pre, L, ids, lc


def test_ac_11_6_1_lock_must_be_argmax(lab):
    pre, L, ids, lc = lab
    cs = CandidateSet.create(L, ids, pre)
    with pytest.raises(LifecycleError, match="argmax"):
        lc.lock(cs, pre, selected_trial=ids[0])
    lk = lc.lock(cs, pre)
    assert lk.selected_trial == ids[1] and lc.state("fam") == Stage.LOCKED
    with pytest.raises(LifecycleError, match="one lock per family"):
        lc.lock(cs, pre)


def test_ac_11_6_2_holdout_runs_once_even_after_restart(lab, tmp_path):
    pre, L, ids, lc = lab
    lc.lock(CandidateSet.create(L, ids, pre), pre)
    out = lc.run_holdout("fam", lambda _: {"sharpe": 0.9, "max_drawdown": -0.1}, pre, "C1", "D")
    assert out["passed"] and lc.state("fam") == Stage.HOLDOUT_PASSED
    fresh = Lifecycle(tmp_path / "lc", L, code_rev=lambda: "rev1", dirty=lambda: False)  # new process
    with pytest.raises(LifecycleError, match="exactly once"):
        fresh.run_holdout("fam", lambda _: {"sharpe": 2.0}, pre, "C1", "D")


def test_crash_during_holdout_consumes_it(lab):
    pre, L, ids, lc = lab
    lc.lock(CandidateSet.create(L, ids, pre), pre)

    def boom(_):
        raise RuntimeError("crash mid-holdout")

    with pytest.raises(RuntimeError):
        lc.run_holdout("fam", boom, pre, "C1", "D")
    assert lc.state("fam") == Stage.HOLDOUT_FAILED
    with pytest.raises(LifecycleError):
        lc.run_holdout("fam", lambda _: {"sharpe": 1.0}, pre, "C1", "D")


@pytest.mark.parametrize("change", ["dirty", "code", "config", "data", "prereg"])
def test_ac_11_6_3_holdout_refuses_changed_world(lab, tmp_path, change):
    pre, L, ids, _ = lab
    state = {"dirty": False, "rev": "rev1"}
    lc = Lifecycle(tmp_path / "lc2", L, code_rev=lambda: state["rev"], dirty=lambda: state["dirty"])
    lc.lock(CandidateSet.create(L, ids, pre), pre)
    cfg_h, data_h, p = "C1", "D", pre
    if change == "dirty":
        state["dirty"] = True
    elif change == "code":
        state["rev"] = "rev2"
    elif change == "config":
        cfg_h = "C9"
    elif change == "data":
        data_h = "D9"
    else:
        p = pre.model_copy(update={"decision_rules": {"min_sharpe": -5.0}})  # loosen the rules after the fact
    with pytest.raises(LifecycleError):
        lc.run_holdout("fam", lambda _: {"sharpe": 1.0, "max_drawdown": 0.0}, p, cfg_h, data_h)
    assert lc.state("fam") == Stage.LOCKED  # refusal does not consume the holdout


def test_ac_11_6_4_and_5_candidate_set_protocol_and_overlap(lab):
    pre, L, ids, _ = lab
    other_cost = L.record(_trial("fam", config={"params": {"lookback": 252}, "costs": {"c": 2}}, prereg_hash=pre.hash()))
    with pytest.raises(LifecycleError, match="protocol"):
        CandidateSet.create(L, [*ids, other_cost], pre)
    assert CandidateSet.create(L, [*ids, other_cost], pre, comparable_fields=frozenset({"params", "costs"}))
    overlap = L.record(_trial("fam", prereg_hash=pre.hash(), eval_window=("2015-01-01", "2020-06-30")))
    with pytest.raises(LifecycleError, match="overlaps the holdout"):
        CandidateSet.create(L, [*ids, overlap], pre)
    explo = L.record(_trial("fam", prereg_hash=pre.hash(), exploratory=True))
    with pytest.raises(LifecycleError, match="exploratory"):
        CandidateSet.create(L, [*ids, explo], pre)
    wrong_pre = L.record(_trial("fam", prereg_hash="someone-else"))
    with pytest.raises(LifecycleError, match="prereg"):
        CandidateSet.create(L, [*ids, wrong_pre], pre)


def test_prereg_grid_and_decision():
    p = Prereg(family="f", hypothesis="h", mechanism="m", dev_window=(date(2012, 1, 1), date(2019, 1, 1)),
               holdout_window=(date(2019, 1, 2), date(2020, 1, 1)), candidate_grid={"lookback": [126, 252]},
               decision_rules={"min_sharpe": 0.5, "max_drawdown": -0.2})
    assert p.in_grid({"lookback": 252}) and not p.in_grid({"lookback": 200})
    assert p.decide({"sharpe": 0.6, "max_drawdown": -0.1}) and not p.decide({"sharpe": 0.6, "max_drawdown": -0.3})


# ------------------------------------------------------------------ §11.7 lineage
def test_ac_11_7_lineage_invalidation_chain(tmp_path):
    st = ArtifactStore(tmp_path)
    df = pd.DataFrame({"x": [1.0, 2.0]})

    def chain(h):
        feat = ArtifactSpec("feature", "mom", "momentum", {"lookback": 252}, data_hash="D", code_rev="r")
        lab_ = ArtifactSpec("label", "fwd", "forward_open_returns", {"h": h}, data_hash="D", code_rev="r")
        pred = ArtifactSpec("prediction", "ridge", "walk_forward_predict", {}, {"features": feat.hash, "labels": lab_.hash})
        bt = ArtifactSpec("backtest", "ridge_bt", "run_backtest", {}, {"predictions": pred.hash})
        return feat, lab_, pred, bt

    a, b = chain(21), chain(5)
    assert a[0].hash == b[0].hash  # features untouched by the label horizon
    assert all(x.hash != y.hash for x, y in zip(a[1:], b[1:], strict=True))
    assert chain(21)[3].hash == a[3].hash  # AC-11.7.2 deterministic
    for spec in a:
        st.save(spec, df)
    pd.testing.assert_frame_equal(st.load_latest("prediction", "ridge", a[2]), df)
    with pytest.raises(StaleArtifact):
        st.load_latest("prediction", "ridge", b[2])  # stale predictions refused under the new label spec
    calls = []
    st.get_or_build(a[2], lambda: calls.append(1) or df)
    assert calls == []  # cache hit
