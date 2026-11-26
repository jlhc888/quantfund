"""SPEC-15 operator daily brief."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from quantfund.cli import app
from quantfund.core.config import DataConfig, FundConfig
from quantfund.execution.broker import PaperBroker
from quantfund.live import run_daily
from quantfund.live.brief import Severity, build_brief, render_html
from quantfund.live.runner import StateStore
from quantfund.pipeline import load_panel
from quantfund.risk.killswitch import KillLevel
from quantfund.risk.limits import RiskLimits

QUIET = {"printer": lambda *_: None}


def _cfg(tmp_path, **kw):
    base = dict(state_dir=str(tmp_path / "state"), ledger_path=str(tmp_path / "ledger.jsonl"),
                data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15),
                construction={"rebalance": "daily", "max_weight": 0.2},
                limits=RiskLimits(max_weight=0.25, max_order_notional_pct=0.3, net_min=-0.2, net_max=0.2))
    return FundConfig(**(base | kw))


@pytest.fixture(scope="module")
def panel():
    return load_panel(FundConfig(data=DataConfig(start="2016-01-01", end="2019-12-31", synthetic_assets=15)))


def _two_runs(cfg, panel):
    broker = PaperBroker(fill_mode="immediate")
    for d in panel.dates[-2:]:
        out = run_daily(cfg, panel, broker, d, **QUIET)
        assert out.status in ("trade", "traded", "hold")
    return broker


def _tree_hash(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*"))
            if p.is_file()}


def _brief(cfg, panel, **kw):
    return build_brief(cfg, panel=panel, as_of=panel.dates[-1], qualification_path=None, **kw)


def _act(b, word):
    hits = [i for i in b.items if i.severity == Severity.ACT and word.lower() in i.title.lower()]
    assert hits, f"no ACT item mentioning {word!r}: {[i.title for i in b.items]}"
    return hits[0]


def test_ac_15_1_and_15_2_clean_book_is_read_only_and_quiet(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    before = _tree_hash(Path(cfg.state_dir))
    b = _brief(cfg, panel)
    assert _tree_hash(Path(cfg.state_dir)) == before  # AC-15.1 byte-identical
    assert b.worst <= Severity.INFO, [i.title for i in b.items if i.severity > Severity.INFO]
    assert b.kpis["sessions"] == 2 and b.kpis["positions"] > 0 and "gross" in b.kpis
    assert {i.area for i in b.items if i.severity == Severity.OK} >= {"system", "run", "risk", "data"}


def test_ac_15_3_kill_switch(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    StateStore(cfg.state_dir).killswitch.trip(KillLevel.FLATTEN, "test", by="pytest")
    assert "kill-reset" in _act(_brief(cfg, panel), "kill switch").command


def test_ac_15_3_halt_sentinel(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    StateStore(cfg.state_dir).halt_file.write_text("maintenance")
    assert _act(_brief(cfg, panel), "HALT").command


def test_ac_15_3_halted_run_and_missing_approval(panel, tmp_path):
    cfg = _cfg(tmp_path, governance={"require_approval": True})
    out = run_daily(cfg, panel, PaperBroker(fill_mode="immediate"), panel.dates[-1], **QUIET)
    assert out.status == "halted_preflight"
    b = _brief(cfg, panel)
    assert _act(b, "halted").command and "approve" in _act(b, "no current approval").command


def test_ac_15_3_unknown_outcome(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    StateStore(cfg.state_dir).journal.append("order_intent", coid="X-1", symbol="AAA", qty=10, ref_price=1.0,
                                             as_of=str(panel.dates[-1].date()))
    assert _act(_brief(cfg, panel), "unknown outcome").command


def test_ac_15_3_recon_break(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    StateStore(cfg.state_dir).journal.append("recon_break", as_of="x", summary="position_breaks=1", breaks=[])
    assert _act(_brief(cfg, panel), "reconcile").command


def test_ac_15_3_missed_sessions_and_stale_data(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    later = panel.dates[-1] + pd.Timedelta(days=14)
    b = build_brief(cfg, panel=panel, as_of=later, qualification_path=None)
    assert "run-daily" in _act(b, "missed").command
    assert _act(b, "stale").command


def test_ac_15_4_corrupt_journal_is_an_item_not_a_crash(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    j = Path(cfg.state_dir) / "journal.jsonl"
    lines = j.read_text().splitlines()
    lines[1] = lines[1].replace('"as_of"', '"as_0f"')
    j.write_text("\n".join(lines) + "\n")
    _act(_brief(cfg, panel), "failed validation")


def test_ac_15_5_dry_run_breach_is_watch(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    StateStore(cfg.state_dir).journal.append("rule_breach", rule="daily_loss", action="PAUSE_SIGNALS",
                                             detail="-4%", dry_run=True)
    b = _brief(cfg, panel)
    assert b.worst == Severity.WATCH
    assert any("dry run" in i.title for i in b.by_severity(Severity.WATCH))


def test_ac_15_6_cli_check_exit_code_and_self_contained_html(panel, tmp_path):
    cfg = _cfg(tmp_path)
    _two_runs(cfg, panel)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    html = tmp_path / "brief.html"
    d = str(panel.dates[-1].date())
    run = CliRunner().invoke(app, ["brief", "--config", str(path), "--as-of", d, "--check", "--html", str(html),
                                   "--qualification", str(tmp_path / "none.json")])
    assert run.exit_code == 0, run.output
    page = html.read_text()
    assert "Daily brief" in page and not re.search(r"(src|href)=\"?https?:", page) and "http" not in page
    StateStore(cfg.state_dir).killswitch.trip(KillLevel.PAUSE_SIGNALS, "test", by="pytest")
    run = CliRunner().invoke(app, ["brief", "--config", str(path), "--as-of", d, "--check", "--no-data", "--json"])
    assert run.exit_code == 1
    assert render_html(_brief(cfg, panel)).count("Act now") >= 1
