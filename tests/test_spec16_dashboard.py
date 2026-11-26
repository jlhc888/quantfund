"""SPEC-16 dashboard and control panel: read-only views, exact analytics, audited controls, preferences, notes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quantfund.backtest.metrics import performance
from quantfund.core.config import FundConfig
from quantfund.core.persist import Journal
from quantfund.dashboard import controls as C
from quantfund.dashboard import data as D
from quantfund.live.brief import BriefItem, Severity
from quantfund.risk.killswitch import KillSwitch

REPO = Path(__file__).resolve().parents[1]


def _tree_hash(*roots: Path) -> dict[str, str]:
    out = {}
    for r in roots:
        if r.exists():
            for f in sorted(r.rglob("*")):
                if f.is_file():
                    out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module")
def view():
    return D.load_strategy(REPO / "configs" / "momentum.yaml")


@pytest.fixture
def cfg(tmp_path):
    return FundConfig(strategy="momentum_12_1", state_dir=str(tmp_path / "state"))


# ------------------------------------------------------------------ 16.1 data
def test_ac_16_1_1_views_never_write(monkeypatch, view):
    monkeypatch.chdir(REPO)
    roots = [REPO / "state", REPO / "research", REPO / "reports"]
    before = _tree_hash(*roots)
    cs = D.discover_configs(REPO / "configs")
    assert "momentum" in cs and "prereg" not in " ".join(cs)
    for _sd, (_n, c) in D.unique_accounts(cs).items():
        D.account_summary(c)
    lf = D.ledger_frame(REPO / "research" / "ledger.jsonl")
    D.family_summary(lf, D.lifecycle_states(REPO / "research" / "lifecycle"))
    D.monthly_table(view.returns), D.sector_exposure(view), D.rank_movers(view.scores)
    D.day_contributions(view, view.returns.index[-3])
    from quantfund.live.brief import build_brief

    build_brief(view.cfg, panel=view.panel)
    C.Notes(REPO / "state" / "dashboard").all(), C.Preferences.load(REPO / "state" / "dashboard")
    assert _tree_hash(*roots) == before


def test_ac_16_1_2_monthly_and_trailing_exact():
    idx = pd.bdate_range("2021-01-01", "2022-12-31")
    r = pd.Series(np.random.default_rng(0).normal(0.0004, 0.01, len(idx)), idx)
    b = pd.Series(np.random.default_rng(1).normal(0.0003, 0.01, len(idx)), idx)
    mt = D.monthly_table(r)
    assert mt.loc[2022, "Mar"] == pytest.approx((1 + r["2022-03"]).prod() - 1, abs=1e-15)
    for y in (2021, 2022):
        assert mt.loc[y, "Year"] == pytest.approx((1 + mt.loc[y, list(D.MONTHS)]).prod() - 1, abs=1e-12)
    tr = D.trailing_returns(r, b)
    assert np.allclose(tr["gap_pp"], (tr["strategy"] - tr["benchmark"]) * 100)
    assert tr.loc["Year to date", "strategy"] == pytest.approx((1 + r["2022"]).prod() - 1)


def test_ac_16_1_3_windows_and_kpis(view):
    ytd = D.window(view.returns, "YTD")
    first = view.returns.index[view.returns.index.year == view.returns.index[-1].year][0]
    assert ytd.index[0] == first and ytd.index[-1] == view.returns.index[-1]
    one = D.window(view.returns, "1Y")
    assert one.index[0] > view.returns.index[-1] - pd.DateOffset(years=1)
    k = D.kpis(view.returns, view.bench)
    p = performance(view.returns, view.bench)
    assert k["sharpe"] == pytest.approx(p["sharpe"]) and k["max_drawdown"] == pytest.approx(p["max_drawdown"])
    assert k["total_return"] == pytest.approx(view.equity.iloc[-1] / view.equity.iloc[0] - 1, rel=1e-9)


def test_ac_16_1_4_day_contributions_sum_to_gross_return(view):
    traded = view.turnover.reindex(view.returns.index).fillna(0) > 0
    quiet = view.returns.index[~traded.to_numpy()][-20:]
    for day in quiet:
        dc = D.day_contributions(view, day)
        assert dc["contrib_pp"].sum() / 100 == pytest.approx(view.gross_returns.loc[day], abs=2e-5), day


def test_ac_16_1_5_parameter_response():
    x = np.repeat(np.arange(10, 110, 10), 5).astype(float)
    y = np.log(x) + np.random.default_rng(3).normal(0, 0.05, len(x))
    df = pd.DataFrame({"p.lookback": x, "sharpe": y})
    pr = D.parameter_response(df, "p.lookback")
    assert pr["spearman"] == pytest.approx(stats.spearmanr(x, y).statistic)
    assert pr["binned"]["median"].is_monotonic_increasing


def test_ac_16_1_6_risk_score_rises_with_planted_drawdown():
    idx = pd.bdate_range("2018-01-01", periods=1000)
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0.0005, 0.01, 1000), idx)
    b = pd.Series(rng.normal(0.0003, 0.01, 1000), idx)
    base = D.risk_score(r, b)
    bad = r.copy()
    bad.iloc[-40:] = -0.01
    hit = D.risk_score(bad, b)
    assert 0 <= base["score"] <= 100 and 0 <= hit["score"] <= 100
    assert hit["score"] > base["score"] + 20 and hit["components"]["drawdown"] == pytest.approx(100.0)


# ------------------------------------------------------------------ 16.2 controls
def test_ac_16_2_1_tighten_and_loosen_requirements(cfg):
    ks = KillSwitch(Path(cfg.state_dir) / "killswitch.json")
    with pytest.raises(C.ControlRefused):
        C.trip_kill(cfg, "FLATTEN", "", "drawdown beyond plan")
    with pytest.raises(C.ControlRefused):
        C.trip_kill(cfg, "FLATTEN", "ana", "short")
    assert not ks.tripped
    C.trip_kill(cfg, "FLATTEN", "ana", "drawdown beyond plan")
    assert ks.level.name == "FLATTEN"
    with pytest.raises(C.ControlRefused):
        C.reset_kill(cfg, "ana", "issue understood and fixed", confirm="wrong")
    assert ks.level.name == "FLATTEN"  # refusal changed nothing
    C.reset_kill(cfg, "ana", "issue understood and fixed", confirm=cfg.strategy)
    assert not ks.tripped

    C.set_halt(cfg, "ana", "vendor outage today")
    assert (Path(cfg.state_dir) / "HALT").exists()
    with pytest.raises(C.ControlRefused):
        C.clear_halt(cfg, "ana", "vendor back online", confirm="")
    C.clear_halt(cfg, "ana", "vendor back online", confirm=cfg.strategy)
    assert not (Path(cfg.state_dir) / "HALT").exists()
    with pytest.raises(C.ControlRefused):
        C.revoke_approval(cfg, "ana", "no approval exists")


def test_ac_16_2_2_audit_journal(cfg):
    C.trip_kill(cfg, "PAUSE_SIGNALS", "ana", "testing the audit trail")
    with pytest.raises(C.ControlRefused):
        C.reset_kill(cfg, "bo", "x", confirm=cfg.strategy)
    assert C.refuse(cfg, "grant_approval", "bo", "wanted live").startswith("quantfund approve")
    j = Journal(Path(cfg.state_dir) / "control_audit.jsonl")
    j.validate()
    ev = j.events()
    kinds = [e["event"] for e in ev]
    assert kinds == ["control_attempt", "control_done", "control_attempt", "control_refused",
                     "control_attempt", "control_refused"]
    assert ev[0]["payload"]["operator"] == "ana" and ev[0]["payload"]["action"] == "trip_kill"
    assert ev[0]["payload"]["reason"] == "testing the audit trail" and ev[0]["payload"]["level"] == "PAUSE_SIGNALS"
    assert "CLI only" in ev[-1]["payload"]["why"]
    assert D.account_summary(cfg)["audit"][-1]["event"] == "control_refused"


def test_ac_16_2_3_preferences_never_hide_act(tmp_path):
    items = [BriefItem(s, a, f"{s.name} {a}") for s in Severity for a in ("risk", "research")]
    prefs = C.Preferences(topics=dict.fromkeys(C.AREAS, "off"))
    kept = C.filter_items(items, prefs)
    assert {i.severity for i in kept} == {Severity.ACT, Severity.WATCH}
    prefs.topics["research"] = "weekly"
    assert not any(i.area == "research" and i.severity <= Severity.INFO for i in C.filter_items(items, prefs, "daily"))
    assert any(i.area == "research" and i.severity == Severity.INFO for i in C.filter_items(items, prefs, "weekly"))
    with pytest.raises(C.ControlRefused):
        prefs.save("", tmp_path)
    prefs.save("ana", tmp_path)
    assert C.Preferences.load(tmp_path).topics["research"] == "weekly"


def test_ac_16_2_4_dry_run_preview_writes_nothing(tmp_path, monkeypatch):
    import shutil

    src = REPO / "state" / "momentum"
    if not (src / "journal.jsonl").exists():
        pytest.skip("no momentum state to preview against")
    shutil.copytree(src, tmp_path / "momentum", ignore=shutil.ignore_patterns(".lock"))
    cfg = FundConfig.load(REPO / "configs" / "momentum.yaml").model_copy(update={"state_dir": str(tmp_path / "momentum")})
    before = _tree_hash(tmp_path)
    out = C.dry_run_preview(cfg, as_of="2023-12-28")
    assert out["status"] in {"dry_run", "skipped_already_logged", "halted_preflight", "hold", "skipped_non_session",
                             "halted_recovery"}, out
    assert _tree_hash(tmp_path) == before


def test_ac_16_2_5_notes_fold(tmp_path):
    n = C.Notes(tmp_path)
    nid = n.create("Would a small IEF sleeve help?", "ana", labels=["Research", "IEF"], priority="Low",
                   strategy="momentum_12_1", anchor_date="2023-10-02")
    n.update(nid, "ana", priority="High", labels=["Research"])
    n.close(nid, "bo")
    assert n.all()[nid]["status"] == "closed" and n.all()[nid]["priority"] == "High"
    n.reopen(nid, "ana")
    got = n.all()[nid]
    assert got["status"] == "open" and got["labels"] == ["Research"] and got["anchor_date"] == "2023-10-02"
    with pytest.raises(C.ControlRefused):
        n.update(nid, "ana", status="closed")
    Journal(tmp_path / "notes.jsonl").validate()


# ------------------------------------------------------------------ 16.3 app
def _page(name):
    import streamlit as st

    from quantfund.dashboard import app as A

    st.markdown(A.CSS, unsafe_allow_html=True)
    A.sidebar()
    getattr(A, name)()


@pytest.mark.parametrize("name", ["page_strategies", "page_accounts", "page_operations", "page_research",
                                  "page_notes"])
def test_ac_16_3_1_every_page_renders(name, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(REPO)
    at = AppTest.from_function(_page, args=(name,), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_ac_16_3_2_cli_binds_localhost():
    from typer.testing import CliRunner

    from quantfund.cli import app

    res = CliRunner().invoke(app, ["dashboard", "--print", "--port", "8600"])
    assert res.exit_code == 0, res.output
    assert "--server.address 127.0.0.1" in res.output and "--server.port 8600" in res.output
