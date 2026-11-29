"""SPEC-19 phase 19b: job runner, notifications and housekeeping."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from quantfund.core.notify import Notifier, secrets_from
from quantfund.ops import housekeeping as H
from quantfund.ops.jobs import JobConfigError, JobRunner, load_jobs, subprocess_executor

ROOT = Path(__file__).resolve().parents[1]
TUE_9AM_NY = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)  # a NYSE session, 09:00 in New York
CHRISTMAS_9AM_NY = datetime(2026, 12, 25, 14, 0, tzinfo=UTC)  # Friday, NYSE holiday

JOBS = """
jobs:
  j:
    enabled: true
    schedule: {time: "07:00", tz: "America/New_York", days: sessions}
    expect_by: "08:00"
    steps:
      - {name: a, cmd: "cmd-a"}
      - {name: b, cmd: "cmd-b", needs: [a]}
      - {name: c, cmd: "cmd-c"}
  k:
    enabled: true
    after: j
    schedule: {time: "07:30", tz: "America/New_York", days: sessions}
    steps:
      - {name: x, cmd: "cmd-x"}
"""


class FakeExec:
    """Scripted outcomes per command: a list of exit codes consumed one per attempt (last one repeats)."""

    def __init__(self, script=None, output=""):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls = []
        self.output = output

    def __call__(self, argv, timeout, env):
        self.calls.append(argv[0])
        codes = self.script.get(argv[0], [0])
        code = codes.pop(0) if len(codes) > 1 else codes[0]
        return code, f"ran {argv[0]}\n{self.output}"


def _runner(tmp_path, text=JOBS, ex=None, clock=TUE_9AM_NY, notifier=None, env=None):
    (tmp_path / "jobs.yaml").write_text(text)
    jobs = load_jobs(tmp_path / "jobs.yaml")
    return JobRunner(tmp_path, jobs, ex or FakeExec(), notifier, env=env or {}, sleep=lambda s: None,
                     clock=lambda: clock)


def test_ac_19_3_1_failure_skips_dependants_not_independents(tmp_path):
    ex = FakeExec({"cmd-a": [1]})
    rec = _runner(tmp_path, ex=ex).run("j")
    assert rec["status"] == "partial"
    assert rec["steps"]["a"]["status"] == "failed"
    assert rec["steps"]["b"]["status"] == "skipped" and "needs" in rec["steps"]["b"]["reason"]
    assert rec["steps"]["c"]["status"] == "success"
    assert ex.calls == ["cmd-a", "cmd-c"]


def test_ac_19_3_1_cycle_and_bad_steps_rejected(tmp_path):
    cyc = JOBS.replace('{name: a, cmd: "cmd-a"}', '{name: a, cmd: "cmd-a", needs: [b]}')
    with pytest.raises(JobConfigError, match="cycle"):
        _runner(tmp_path, cyc)
    with pytest.raises(JobConfigError, match="unknown step"):
        _runner(tmp_path, JOBS.replace("needs: [a]", "needs: [zz]"))
    with pytest.raises(JobConfigError, match="without 'quantfund'"):
        _runner(tmp_path, JOBS.replace('cmd: "cmd-c"', 'cmd: "quantfund backtest"'))
    (tmp_path / "j.yaml").write_text(JOBS)
    with pytest.raises(JobConfigError, match="unknown quantfund command"):
        load_jobs(tmp_path / "j.yaml", commands={"cmd-a", "cmd-b"})


def test_shipped_job_file_uses_real_commands():
    from quantfund.cli import app

    names = {c.name or c.callback.__name__.replace("_", "-") for c in app.registered_commands}
    jobs = load_jobs(ROOT / "configs" / "jobs.yaml", names)
    assert {"nightly-data", "nightly-backtest", "daily-trade", "weekly-housekeeping"} <= set(jobs)
    assert not any(j.enabled for j in jobs.values())  # nothing runs until the operator enables it


def test_ac_19_3_2_retry_then_success(tmp_path):
    text = JOBS.replace('{name: c, cmd: "cmd-c"}', '{name: c, cmd: "cmd-c", retries: 2}')
    rec = _runner(tmp_path, text, FakeExec({"cmd-c": [1, 0]})).run("j")
    assert rec["status"] == "success"
    assert rec["steps"]["c"]["attempts"] == 2


def test_ac_19_3_2_timeout_kills_the_step(tmp_path, monkeypatch):
    slow = tmp_path / "slowpy"
    slow.write_text("#!/bin/sh\nsleep 5\n")
    slow.chmod(0o755)
    monkeypatch.setattr("sys.executable", str(slow))
    t0 = time.monotonic()
    code, out = subprocess_executor(tmp_path)(("anything",), 0.5, dict(os.environ))
    assert time.monotonic() - t0 < 4
    assert code == -9 and "timeout" in out


def test_ac_19_3_3_concurrent_run_and_holiday(tmp_path):
    jr = _runner(tmp_path)
    (tmp_path / "state" / "jobs").mkdir(parents=True)
    lock = tmp_path / "state" / "jobs" / "j.lock"
    lock.write_text(str(os.getpid()))  # a live process holds it
    assert jr.run("j")["status"] == "already_running"
    lock.write_text("999999")  # a dead process: stale lock is taken over
    assert jr.run("j")["status"] == "success"
    assert not lock.exists()
    (tmp_path / "h").mkdir()
    hol = _runner(tmp_path / "h", clock=CHRISTMAS_9AM_NY)
    rec = hol.run("j")
    assert rec["status"] == "skipped" and "not a scheduled day" in rec["reason"]
    assert hol.run("j", force=True)["status"] == "success"


def test_ac_19_3_4_logs_and_alerts_never_contain_a_key(tmp_path):
    planted = "sk_live_PLANTED_9f8e7d"
    env = {"QF_FMP_KEY": planted}
    n = Notifier(tmp_path / "state" / "notifications.jsonl", secrets=secrets_from(env))
    ex = FakeExec({"cmd-a": [1]}, output=f"GET https://x/?apikey={planted} failed")
    rec = _runner(tmp_path, ex=ex, notifier=n, env=env).run("j")
    logs = list((tmp_path / "state" / "jobs" / rec["run_id"]).glob("*.log"))
    assert logs
    for p in logs:
        assert planted not in p.read_text()
    assert "[REDACTED:QF_FMP_KEY]" in (tmp_path / "state" / "jobs" / rec["run_id"] / "a.log").read_text()
    alerts = (tmp_path / "state" / "notifications.jsonl").read_text()
    assert planted not in alerts and "PARTIAL" in alerts


def test_ac_19_3_5_stale_until_success(tmp_path):
    jr = _runner(tmp_path)
    assert jr.stale() == ["j"]  # 09:00 > expect_by 08:00, no success today
    jr.run("j")
    assert jr.stale() == []


def test_due_runs_once_per_day_and_after_rule(tmp_path):
    early = _runner(tmp_path, clock=datetime(2026, 12, 1, 11, 0, tzinfo=UTC))  # 06:00 New York
    assert early.due() == []
    jr = _runner(tmp_path, ex=FakeExec({"cmd-a": [1]}))
    recs = jr.tick()
    assert [r["job"] for r in recs] == ["j", "k"]
    assert recs[1]["status"] == "skipped" and "has not succeeded" in recs[1]["reason"]
    assert jr.due() == []  # attempted today: not again


def test_ac_19_3_6_install_without_write_writes_nothing(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from quantfund.cli import app

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    res = CliRunner().invoke(app, ["job-install", "--root", str(tmp_path)])
    assert res.exit_code == 0 and "<key>StartInterval</key>" in res.output and "job-tick" in res.output
    assert list(home.rglob("*")) == []
    assert not (tmp_path / "state").exists()


def test_ac_19_4_1_failing_channel_does_not_fail_others(tmp_path):
    def bad_post(url, body):
        raise ConnectionError("down")

    n = Notifier(tmp_path / "n.jsonl", ("macos", "webhook"), "https://hooks.invalid/x", post=bad_post,
                 run=lambda argv: None)
    assert n("hello") == ["webhook"]
    assert json.loads((tmp_path / "n.jsonl").read_text())["message"] == "hello"
    rec = _runner(tmp_path, notifier=n).run("j")
    assert rec["status"] == "success"


def test_ac_19_4_2_backup_verifies_and_rotates(tmp_path):
    (tmp_path / "state" / "s").mkdir(parents=True)
    (tmp_path / "state" / "s" / "book.json").write_text('{"cash": 1}')
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "ledger.jsonl").write_text("{}\n")
    for v in (1, 2):
        d = tmp_path / "data_store" / "prices" / f"v={v}"
        d.mkdir(parents=True)
        (d / "data.parquet").write_bytes(b"x" * v)
    reps = [H.backup(tmp_path, keep=2, now=datetime(2026, 12, d, tzinfo=UTC)) for d in (1, 2, 3)]
    assert all(r["verified"] for r in reps) and reps[-1]["removed"] == ["20261201T000000Z"]
    last = Path(reps[-1]["path"])
    assert (last / "data_store" / "prices" / "v=2").exists() and not (last / "data_store" / "prices" / "v=1").exists()
    assert H.verify(last) == []
    (last / "state" / "s" / "book.json").write_text('{"cash": 2}')
    assert H.verify(last) == ["state/s/book.json"]


def test_ac_19_4_2_prune_lists_by_default_and_never_deletes_evidence(tmp_path):
    old = time.time() - 40 * H.DAY
    runs = tmp_path / "runs"
    for name in ("20260101T000000-referenced", "20260101T000000-orphan", "20261129T000000-young"):
        (runs / name).mkdir(parents=True)
    (runs / ".20260101T000000-x.tmp").mkdir()
    for p in runs.iterdir():
        if "young" not in p.name:
            os.utime(p, (old, old))
    (tmp_path / "research").mkdir()
    (tmp_path / "research" / "ledger.jsonl").write_text(
        json.dumps({"event": "trial", "payload": {"trial_id": "t1", "run_id": "20260101T000000-referenced"}}) + "\n")
    for v in range(1, 5):
        (tmp_path / "data_store" / "prices" / f"v={v}").mkdir(parents=True)
    logs = tmp_path / "state" / "jobs" / "20260101-j"
    logs.mkdir(parents=True)
    os.utime(logs, (old, old))

    plan = H.prune_plan(tmp_path, keep_versions=2)
    kinds = {(i["kind"], Path(i["path"]).name) for i in plan}
    assert kinds == {("store_version", "v=1"), ("store_version", "v=2"), ("orphan_bundle", "20260101T000000-orphan"),
                     ("partial_bundle", ".20260101T000000-x.tmp"), ("job_logs", "20260101-j")}
    H.prune(plan)  # no apply: nothing deleted
    assert (runs / "20260101T000000-orphan").exists() and (tmp_path / "data_store" / "prices" / "v=1").exists()
    H.prune(plan, apply=True)
    assert (runs / "20260101T000000-referenced").exists() and (runs / "20261129T000000-young").exists()
    assert not (runs / "20260101T000000-orphan").exists()
    assert sorted(p.name for p in (tmp_path / "data_store" / "prices").iterdir()) == ["v=3", "v=4"]


def test_dedupe_raw_hard_links_identical_payloads(tmp_path):
    a = tmp_path / "prices" / "v=1" / "raw.json"
    b = tmp_path / "prices" / "v=2" / "raw.json"
    c = tmp_path / "raw" / "fmp" / "k1.json"
    for p in (a, b, c):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{" + '"x": 1, ' * 400 + '"y": 2}')
    (tmp_path / "prices" / "v=2" / "data.parquet").write_text("{" + '"x": 1, ' * 400 + '"y": 2}')  # not raw: untouched
    rep = H.dedupe_raw(tmp_path)
    assert rep == {"files": 3, "linked": 2, "bytes_saved": 2 * a.stat().st_size}
    assert os.path.samefile(a, b) and os.path.samefile(a, c)
    assert not os.path.samefile(a, tmp_path / "prices" / "v=2" / "data.parquet")
    assert H.dedupe_raw(tmp_path)["linked"] == 0
