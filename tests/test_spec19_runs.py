"""SPEC-19 phase 19a: immutable run bundles and HTML tear sheets."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from quantfund.core.config import FundConfig
from quantfund.pipeline import backtest, compute_scores, compute_targets
from quantfund.research import runs as R
from quantfund.research.ledger import Ledger, Trial

T0 = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def setup(panel):
    cfg = FundConfig()
    scores = compute_scores(panel, cfg)
    res = backtest(panel, cfg, compute_targets(panel, cfg, scores=scores))
    close = panel.field("close", adjusted=True)
    return cfg, panel, scores, res, close


def _trial(cfg, res, **kw):
    return Trial(family="fam", hypothesis="h", config=cfg.model_dump(), metrics={}, evidence="full_sample",
                 eval_window=(str(res.returns.index[0].date()), str(res.returns.index[-1].date())), **kw)


def _write(root, setup, now=T0, cfg=None, data_hash="d1", trial=None):
    cfg0, panel, scores, res, close = setup
    cfg = cfg or cfg0
    trial = trial or _trial(cfg, res)
    rid = R.write_bundle(root, cfg=cfg, result=res, trial=trial, data_hash=data_hash, code_rev="abc123",
                         bench_close=close.iloc[:, 0], scores=scores, open_px=panel.field("open", adjusted=True),
                         asset_close=close, cost_grid={1.0: res.returns, 2.0: res.returns * 0.9}, n_trials=3.0,
                         tearsheet_md="# md", now=now)
    return rid, trial


def test_ac_19_1_1_complete_bundle_and_trial_points_at_it(tmp_path, setup):
    rid, trial = _write(tmp_path / "runs", setup)
    p = tmp_path / "runs" / rid
    for f in R.BUNDLE_FILES + R.FACTOR_FILES:
        assert (p / f).exists(), f
    assert trial.run_id == rid
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.record(trial)
    assert ledger.get(trial.trial_id)["run_id"] == rid
    m = json.loads((p / "manifest.json").read_text())
    assert m["trial_id"] == trial.trial_id and m["config_hash"] == setup[0].config_hash()
    assert [r["run_id"] for r in R.index(tmp_path / "runs")] == [rid]


def test_ac_19_1_1_crash_mid_write_leaves_no_bundle(tmp_path, setup, monkeypatch):
    import quantfund.research.tearsheet_html as H

    def boom(_):
        raise RuntimeError("disk full")

    monkeypatch.setattr(H, "render_all", boom)
    with pytest.raises(RuntimeError):
        _write(tmp_path / "runs", setup)
    left = [p.name for p in (tmp_path / "runs").iterdir() if p.name != "_static"]
    assert left == []
    assert R.index(tmp_path / "runs") == []


def test_ac_19_1_2_same_inputs_same_spec_and_returns(tmp_path, setup):
    a, _ = _write(tmp_path / "runs", setup, now=T0)
    b, _ = _write(tmp_path / "runs", setup, now=datetime(2026, 11, 30, tzinfo=UTC))
    assert a != b and a.split("-")[1] == b.split("-")[1]
    ra = pd.read_parquet(tmp_path / "runs" / a / "returns.parquet")
    rb = pd.read_parquet(tmp_path / "runs" / b / "returns.parquet")
    pd.testing.assert_frame_equal(ra, rb)
    c, _ = _write(tmp_path / "runs", setup, now=T0, data_hash="d2")
    assert c.split("-")[1] != a.split("-")[1]


def test_ac_19_1_3_compare_reports_config_and_data_changes(tmp_path, setup):
    cfg = setup[0]
    a, _ = _write(tmp_path / "runs", setup)
    cfg2 = cfg.model_copy(update={"params": {"lookback": 126}})
    b, _ = _write(tmp_path / "runs", setup, now=datetime(2026, 11, 30, tzinfo=UTC), cfg=cfg2, data_hash="d2")
    d = R.compare(R.resolve(tmp_path / "runs", a), R.resolve(tmp_path / "runs", b[:12]))
    assert d["config"]["params.lookback"] == (None, 126)
    assert d["identity"]["data_hash"] == ("d1", "d2")
    assert set(d["metrics"]) == set(R.HEADLINE)


def test_ac_19_2_1_monthly_heatmap_matches_compounding(tmp_path, setup):
    rid, _ = _write(tmp_path / "runs", setup)
    r = pd.read_parquet(tmp_path / "runs" / rid / "returns.parquet")["portfolio"]
    table = R.monthly_returns(r)
    direct = (1 + r).resample("ME").prod() - 1
    for ts, v in direct.items():
        assert table.loc[ts.year, ts.month] == pytest.approx(v, abs=1e-9)
    for y, v in ((1 + r).resample("YE").prod() - 1).items():
        assert table.loc[y.year, "YTD"] == pytest.approx(v, abs=1e-9)
    # a known series: +10% then -10% within one month compounds to -1%
    s = pd.Series([0.1, -0.1], index=pd.to_datetime(["2024-03-01", "2024-03-04"]))
    assert R.monthly_returns(s).loc[2024, 3] == pytest.approx(-0.01)
    assert np.isnan(R.monthly_returns(s).loc[2024, 4])


def test_ac_19_2_2_tear_sheets_offline_and_labelled(tmp_path, setup):
    rid, _ = _write(tmp_path / "runs", setup)
    p = tmp_path / "runs" / rid
    for name in ("returns", "factor", "transactions"):
        html = (p / f"{name}_tear_sheet.html").read_text()
        assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:)?//""", html), name
        assert '<script src="plotly.min.js">' in html
        assert "evidence: full_sample" in html and "window: " in html and "trials in family (raw K): 3" in html
        assert "never be locked" in html  # full-sample warning
    assert (p / "plotly.min.js").stat().st_size > 1_000_000
    assert "Monthly returns" in (p / "returns_tear_sheet.html").read_text()


def test_bundle_without_scores_still_renders(tmp_path, setup):
    cfg, panel, scores, res, close = setup
    rid = R.write_bundle(tmp_path / "runs", cfg=cfg, result=res, trial=_trial(cfg, res), data_hash="d",
                         code_rev="x", now=T0)
    p = tmp_path / "runs" / rid
    assert "No scores were saved" in (p / "factor_tear_sheet.html").read_text()
    assert not (p / "factor.parquet").exists()


def test_cli_backtest_writes_bundle_and_runs_commands(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from quantfund.cli import app

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "200")
    run = CliRunner().invoke(app, ["backtest"])
    assert run.exit_code == 0, run.output
    rows = R.index("runs")
    assert len(rows) == 1
    trial = Ledger("research/ledger.jsonl").trials()[-1]
    assert trial["run_id"] == rows[0]["run_id"]
    out = CliRunner().invoke(app, ["runs-list"]).output
    assert rows[0]["run_id"][:15] in out
    show = CliRunner().invoke(app, ["runs-show", rows[0]["run_id"][:15]])
    assert show.exit_code == 0 and trial["trial_id"] in show.output
