"""SPEC-04 acceptance tests."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantfund.labels import forward_open_returns
from quantfund.models import CrossSectionalPreprocessor, RidgeModel, walk_forward_predict
from quantfund.research import ic
from quantfund.research.cv import PurgedWalkForward, WalkForwardConfig
from quantfund.signals import REGISTRY, AgentSignal, gate, get_strategy


def test_ac_04_1_1_preprocessor_fit_only_on_train():
    rng = np.random.default_rng(0)
    tr = pd.DataFrame(rng.standard_normal((500, 3)), columns=list("abc"))
    te1 = pd.DataFrame(rng.standard_normal((100, 3)) * 50, columns=list("abc"))
    p = CrossSectionalPreprocessor().fit(tr)
    before = {k: v.copy() for k, v in p.params_.items()}
    p.transform(te1)
    for k in before:
        pd.testing.assert_series_equal(before[k], p.params_[k])
    bound = np.maximum((p.params_["hi"] - p.params_["mean"]).abs(), (p.params_["lo"] - p.params_["mean"]).abs())
    assert (p.transform(te1).abs().max() <= bound / p.params_["std"] + 1e-9).all()


def _setup(panel, h=21):
    from quantfund.signals.strategies import _ml_features

    feats = {k: v.drop(columns=["BENCH"]) for k, v in _ml_features(panel).items()}
    label = forward_open_returns(panel.field("open", adjusted=True), h).drop(columns=["BENCH"]).rank(axis=1, pct=True) - 0.5
    cv = PurgedWalkForward(WalkForwardConfig(train_min=504, test_size=252, label_horizon=h))
    return feats, label, cv


def test_ac_04_3_1_ridge_finds_planted_signal_and_not_noise(big_panel):
    feats, label, cv = _setup(big_panel)
    pred = walk_forward_predict(feats, label, lambda: RidgeModel(purge=21), cv)
    fwd = forward_open_returns(big_panel.field("open", adjusted=True), 21).drop(columns=["BENCH"])
    assert ic.ic_series(pred, fwd).mean() > 0.02
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.standard_normal(label.shape), index=label.index, columns=label.columns)
    pred_n = walk_forward_predict(feats, noise, lambda: RidgeModel(purge=21), cv)
    assert abs(ic.ic_series(pred_n, noise).mean()) < 0.02


def test_ac_04_3_2_no_in_sample_predictions(big_panel):
    feats, label, cv = _setup(big_panel)
    pred, folds = walk_forward_predict(feats, label, lambda: RidgeModel(alphas=[10.0]), cv, return_folds=True)
    first_test = folds[0]["test"][0]
    assert pred.loc[: first_test - pd.Timedelta(days=1)].isna().all().all()
    for f in folds:
        assert f["train"][1] < f["test"][0]


@pytest.mark.parametrize("name", ["momentum_12_1", "short_reversal", "low_vol", "regime_relative", "composite"])
def test_strategies_are_pure_and_masked(panel, name):
    a = get_strategy(name)(panel, {})
    b = get_strategy(name)(panel, {})
    pd.testing.assert_frame_equal(a, b)
    assert "BENCH" not in a.columns or a["BENCH"].isna().all()
    assert a.iloc[:200].isna().all().all()  # min_history=252 => nothing eligible early


def test_strategy_causal_on_truncated_panel(panel):
    full = get_strategy("momentum_12_1")(panel, {})
    cut = panel.dates[700]
    sub = get_strategy("momentum_12_1")(panel.between(end=cut), {})
    pd.testing.assert_series_equal(full.loc[cut], sub.loc[cut], check_names=False)


def test_registry_has_expected_strategies():
    assert {"momentum_12_1", "short_reversal", "low_vol", "regime_relative", "ml_ridge", "ml_gbm", "composite"} <= set(REGISTRY)


def _sig(**kw):
    base = dict(symbol="S001", as_of=date(2025, 3, 3), direction="LONG", conviction=80, horizon_days=21,
                thesis="margin expansion", evidence=["10-K:2024:p45"], model_id="m1", prompt_hash="abc", trace_id="t1")
    return AgentSignal(**(base | kw))


def test_ac_04_6_1_agent_gate():
    cut = {"m1": date(2024, 12, 31)}
    scores, rej = gate([_sig(), _sig(symbol="S002", evidence=[]), _sig(symbol="S003", as_of=date(2024, 6, 1)),
                        _sig(symbol="ZZZ"), _sig(symbol="S004", conviction=30), _sig(symbol="S005", direction="SHORT")],
                       universe={"S001", "S002", "S003", "S004", "S005"}, as_of=date(2025, 3, 3), model_cutoffs=cut)
    reasons = {r.signal.symbol: r.reason for r in rej}
    assert reasons == {"S002": "INSUFFICIENT_EVIDENCE", "S003": "CONTAMINATED_BEFORE_CUTOFF",
                       "ZZZ": "NOT_IN_UNIVERSE", "S004": "LOW_CONVICTION"}
    assert scores.to_dict() == {"S001": 0.8, "S005": -0.8}
