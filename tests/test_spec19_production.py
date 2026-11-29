"""SPEC-19 phase 19c: the production pointer."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import yaml

from quantfund.core.config import DataConfig, FundConfig
from quantfund.core.persist import CorruptStateError
from quantfund.execution.broker import Mode, PaperBroker, ShadowBroker
from quantfund.live import run_daily
from quantfund.live.governance import ApprovalStore, new_approval
from quantfund.live.production import Production, ProductionError, export_config, production_check
from quantfund.pipeline import backtest
from quantfund.research import runs as R
from quantfund.research.ledger import Ledger, Trial
from quantfund.research.lifecycle import CandidateSet, Lifecycle, Prereg
from quantfund.risk.limits import RiskLimits

PRE = Prereg(family="fam", hypothesis="h", mechanism="m", dev_window=(date(2012, 1, 1), date(2019, 12, 31)),
             holdout_window=(date(2020, 1, 1), date(2021, 12, 31)), candidate_grid={"lookback": [126, 252]})


@pytest.fixture(scope="module")
def result(panel):
    return backtest(panel, FundConfig())


def _trial(cfg, mu_returns, **kw):
    return Trial(family="fam", hypothesis="h", config=cfg.model_dump(), metrics={"sharpe": 1.0}, data_hash="D",
                 prereg_hash=PRE.hash(), eval_window=("2015-01-01", "2019-06-30"), **kw)


class Lab:
    """A complete evidence chain: two trials, the better one bundled, locked, holdout passed, approved."""

    def __init__(self, tmp_path, result, holdout=True, approve=True):
        self.cfg = FundConfig(params={"lookback": 252}, state_dir=str(tmp_path / "state"))
        self.runs = tmp_path / "runs"
        self.ledger = Ledger(tmp_path / "ledger.jsonl")
        self.lc = Lifecycle(tmp_path / "lc", self.ledger, code_rev=lambda: "rev1", dirty=lambda: False)
        self.approvals = ApprovalStore(self.cfg.state_dir)
        self.prod = Production(self.cfg.state_dir)
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2015-01-01", periods=1000)
        weak = _trial(self.cfg.model_copy(update={"params": {"lookback": 126}}), None)
        self.ledger.record(weak, returns=pd.Series(0.0001 + 0.01 * rng.standard_normal(1000), idx))
        self.strong = _trial(self.cfg, None)
        self.run_id = R.write_bundle(self.runs, cfg=self.cfg, result=result, trial=self.strong, data_hash="D",
                                     code_rev="rev1", now=datetime(2026, 11, 1, tzinfo=UTC))
        self.ledger.record(self.strong, returns=pd.Series(0.0009 + 0.01 * rng.standard_normal(1000), idx))
        self.lock = self.lc.lock(CandidateSet.create(self.ledger, [weak.trial_id, self.strong.trial_id], PRE), PRE)
        assert self.lock.selected_trial == self.strong.trial_id
        if holdout:
            self.lc.run_holdout("fam", lambda _: {"sharpe": 0.9, "max_drawdown": -0.1}, PRE,
                                self.cfg.config_hash(), "D")
        if approve:
            self.approvals.grant(new_approval(self.cfg, Mode.PAPER, "jon", lock_id=self.lock.lock_id))

    def bundle(self, run_id=None):
        return R.resolve(self.runs, run_id or self.run_id)

    def checks(self, cfg=None, run_id=None, dirty=False, now=None):
        return self.prod.promote_checks(cfg or self.cfg, self.bundle(run_id), self.ledger, self.lc, self.approvals,
                                        dirty, now)[0]

    def promote(self, run_id=None, **kw):
        return self.prod.promote(self.cfg, self.bundle(run_id), self.ledger, self.lc, self.approvals, "jon",
                                 kw.get("reason", "holdout passed"), False)


def test_promote_happy_path(tmp_path, result):
    lab = Lab(tmp_path, result)
    assert lab.checks() == []
    v = lab.promote()
    assert v["version"] == 1 and v["run_id"] == lab.run_id and v["lock_id"] == lab.lock.lock_id
    assert v["approval"]["stage"] == "paper" and v["previous"] is None
    with pytest.raises(ProductionError, match="already production v1"):
        lab.promote()


def test_ac_19_5_1_promotion_refusals(tmp_path, result):
    lab = Lab(tmp_path / "a", result, holdout=False, approve=False)
    reasons = " | ".join(lab.checks())
    assert "need HOLDOUT_PASSED" in reasons and "no current approval" in reasons

    lab = Lab(tmp_path / "b", result)
    other = lab.cfg.model_copy(update={"initial_capital": 2e6})
    assert any("config hash" in r for r in lab.checks(cfg=other))
    assert any("dirty" in r for r in lab.checks(dirty=True))
    assert any("expired" in r for r in lab.checks(now=datetime.now(UTC) + timedelta(days=365)))
    lab.approvals.grant(new_approval(other, Mode.PAPER, "jon"))  # an approval for a different config
    assert any("approval is for config" in r for r in lab.checks())

    lab = Lab(tmp_path / "c", result)
    unsafe = _trial(lab.cfg, None, survivorship_unsafe=True)
    rid = R.write_bundle(lab.runs, cfg=lab.cfg, result=result, trial=unsafe, data_hash="D", code_rev="rev1",
                         now=datetime(2026, 11, 2, tzinfo=UTC))
    lab.ledger.record(unsafe)
    reasons = " | ".join(lab.checks(run_id=rid))
    assert "survivorship_unsafe" in reasons and "not the locked selection" in reasons
    with pytest.raises(ProductionError, match="refused"):
        lab.promote(run_id=rid)
    assert lab.prod.current() is None


def test_ac_19_5_2_rollback_appends_and_chain_verifies(tmp_path, result):
    lab = Lab(tmp_path, result)
    v1 = lab.promote()
    rid2 = R.write_bundle(lab.runs, cfg=lab.cfg, result=result, trial=lab.strong, data_hash="D", code_rev="rev1",
                          now=datetime(2026, 11, 5, tzinfo=UTC))
    v2 = lab.promote(run_id=rid2)
    assert (v2["version"], v2["previous"], v2["run_id"]) == (2, 1, rid2)
    v3 = lab.prod.rollback("jon", "bad fills")
    assert (v3["version"], v3["kind"], v3["restores"], v3["rolled_back_from"]) == (3, "rollback", 1, 2)
    assert v3["run_id"] == v1["run_id"] and v3["config_hash"] == v1["config_hash"]
    with pytest.raises(ProductionError, match="no earlier version"):
        lab.prod.rollback("jon", "again")
    assert [v["version"] for v in lab.prod.versions()] == [1, 2, 3]
    lab.prod.journal.validate()
    out = export_config(lab.bundle(v3["run_id"]), tmp_path / "restored.yaml")
    assert FundConfig.model_validate(yaml.safe_load(out.read_text())).config_hash() == v3["config_hash"]
    text = lab.prod.path.read_text().replace(v1["run_id"], "20990101T000000-forged00", 1)
    lab.prod.path.write_text(text)
    with pytest.raises(CorruptStateError):
        lab.prod.versions()


@pytest.fixture()
def live(tmp_path):
    cfg = FundConfig(state_dir=str(tmp_path / "state"), ledger_path=str(tmp_path / "ledger.jsonl"),
                     data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15),
                     construction={"rebalance": "daily", "max_weight": 0.2},
                     limits=RiskLimits(max_weight=0.25, max_order_notional_pct=0.3, net_min=-0.2, net_max=0.2))
    from quantfund.pipeline import load_panel

    return cfg, load_panel(cfg)


def _seed(cfg, config_hash):
    Production(cfg.state_dir)._append({"version": 1, "kind": "promote", "previous": None, "run_id": "r",
                                       "config_hash": config_hash, "by": "jon", "at": "t", "reason": "r"})


def test_ac_19_5_3_paper_halts_on_mismatch_shadow_continues(live, tmp_path):
    cfg, panel = live
    _seed(cfg, "not-this-config")
    paper = PaperBroker(cfg.initial_capital, state_path=tmp_path / "paper.json", fill_mode="immediate")
    out = run_daily(cfg, panel, paper, panel.dates[-1], printer=lambda *_: None)
    assert out.status == "halted_preflight" and "production_version" in out.detail["preflight"]
    assert "[FAIL] production_version" in out.detail["preflight"]

    cfg_s = cfg.model_copy(update={"state_dir": str(tmp_path / "shadow_state")})
    _seed(cfg_s, "not-this-config")
    shadow = ShadowBroker(cfg.initial_capital, state_path=tmp_path / "shadow.json")
    out = run_daily(cfg_s, panel, shadow, panel.dates[-1], printer=lambda *_: None)
    assert out.status != "halted_preflight"


def test_production_check_cases(live, tmp_path):
    cfg, _ = live
    paper = PaperBroker(cfg.initial_capital, state_path=tmp_path / "p.json")
    assert production_check(cfg, paper, cfg.state_dir) is None  # paper, nothing promoted: SPEC-08 rules unchanged

    class Live:
        mode = Mode.LIVE

    ok, why = production_check(cfg, Live(), cfg.state_dir)  # real money always needs a production version
    assert not ok and "no production version" in why
    _seed(cfg, cfg.config_hash())
    ok, why = production_check(cfg, paper, cfg.state_dir)
    assert ok and "production v1" in why


def test_cli_production_show_and_refusal(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from quantfund.cli import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "200")
    assert "no production version" in CliRunner().invoke(app, ["production-show"]).output
    res = CliRunner().invoke(app, ["production-promote", "--run", "nope", "--by", "jon", "--reason", "x"])
    assert res.exit_code == 1
    res = CliRunner().invoke(app, ["production-rollback", "--by", "jon", "--reason", "x"])
    assert res.exit_code == 1 and "nothing to roll back" in res.output
