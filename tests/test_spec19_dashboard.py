"""SPEC-19 phase 19d: dashboard views over run bundles, jobs and the production pointer."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from quantfund.core.config import FundConfig
from quantfund.dashboard import data as D
from quantfund.live.production import Production
from quantfund.pipeline import backtest
from quantfund.research import runs as R
from quantfund.research.ledger import Trial

REPO = Path(__file__).resolve().parents[1]


def _tree(root: Path) -> dict[str, str]:
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(root.rglob("*")) if f.is_file()} | {
        str(d): "dir" for d in root.rglob("*") if d.is_dir()}


@pytest.fixture(scope="module")
def bundles(panel, tmp_path_factory):
    root = tmp_path_factory.mktemp("dash")
    cfg = FundConfig.load(REPO / "configs" / "momentum.yaml").model_copy(update={"state_dir": str(root / "state")})
    res = backtest(panel, FundConfig())
    close = panel.field("close", adjusted=True)
    ids = []
    for day, mult in ((1, 1.0), (2, 0.5)):
        r = res if mult == 1.0 else type(res)(**{**res.__dict__, "returns": res.returns * mult})
        t = Trial(family="f", hypothesis="h", config=cfg.model_dump(), metrics={}, evidence="dev_backtest",
                  eval_window=("2015-01-01", "2019-12-31"))
        ids.append(R.write_bundle(root / "runs", cfg=cfg, result=r, trial=t, data_hash="d", code_rev="x",
                                  bench_close=close.iloc[:, 0], now=datetime(2026, 11, day, tzinfo=UTC)))
    return root, cfg, ids


def test_ac_19_6_1_snapshot_equals_bundle_metrics(bundles):
    root, cfg, (first, latest) = bundles
    before = _tree(root)
    snap = D.run_snapshot(root / "runs", cfg.state_dir, cfg.strategy)
    assert snap["source"] == "latest run" and snap["run_id"] == latest
    mx = json.loads((root / "runs" / latest / "metrics.json").read_text())
    for k in ("cagr", "sharpe", "max_drawdown"):
        assert snap[k] == mx["net"][k]
        assert snap[f"bench_{k}"] == mx["benchmark"][k]
    assert _tree(root) == before  # building the views wrote nothing (not even the state folder)
    assert not Path(cfg.state_dir).exists()

    Production(cfg.state_dir)._append({"version": 1, "kind": "promote", "previous": None, "run_id": first,
                                       "config_hash": cfg.config_hash(), "by": "jon", "at": "2026-11-03", "reason": "r"})
    snap = D.run_snapshot(root / "runs", cfg.state_dir, cfg.strategy)
    assert snap["source"] == "production v1" and snap["run_id"] == first
    assert snap["sharpe"] == json.loads((root / "runs" / first / "metrics.json").read_text())["net"]["sharpe"]
    ps = D.production_state(cfg.state_dir)
    assert ps["current"]["version"] == 1 and ps["error"] is None


def test_runs_frame_and_missing_folders(bundles, tmp_path):
    root, cfg, ids = bundles
    rf = D.runs_frame(root / "runs", cfg.strategy)
    assert list(rf["run_id"]) == ids[::-1]
    assert D.runs_frame(root / "runs", "other").empty
    assert D.run_snapshot(tmp_path / "none", tmp_path / "state", "x") is None
    assert not (tmp_path / "state").exists() and not (tmp_path / "none").exists()


def test_jobs_status_reads_without_running(tmp_path):
    from quantfund.ops.jobs import JobRunner, load_jobs

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "jobs.yaml").write_text("""
jobs:
  j:
    enabled: true
    schedule: {time: "00:00", tz: "America/New_York", days: daily}
    expect_by: "00:01"
    steps:
      - {name: a, cmd: "cmd-a"}
""")
    js = D.jobs_status(tmp_path)
    assert js["error"] is None and js["jobs"][0]["status"] == "never run"
    assert not (tmp_path / "state").exists()  # reading created nothing
    jr = JobRunner(tmp_path, load_jobs(tmp_path / "configs" / "jobs.yaml"), lambda *a: (0, "hello"),
                   sleep=lambda s: None)
    rec = jr.run("j")
    before = _tree(tmp_path)
    js = D.jobs_status(tmp_path)
    row = js["jobs"][0]
    assert row["status"] == "success" and row["run_id"] == rec["run_id"] and not row["stale"]
    assert "hello" in D.job_log(tmp_path, rec["run_id"], "a")
    assert _tree(tmp_path) == before
    assert "no job file" in D.jobs_status(tmp_path / "nowhere")["error"]


def _runs_page(runs_dir):
    from pathlib import Path  # AppTest runs this function's source on its own: imports must be inside

    import streamlit as st

    from quantfund.dashboard import app as A

    A.RUNS_DIR = Path(runs_dir)
    st.markdown(A.CSS, unsafe_allow_html=True)
    A.sidebar()
    A.page_strategies()
    A.page_operations()


def test_pages_render_with_bundles(bundles, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root, _, _ = bundles
    monkeypatch.chdir(REPO)
    at = AppTest.from_function(_runs_page, args=(str(root / "runs"),), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "Run snapshot" in text
