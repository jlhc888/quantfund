"""Scheduled jobs (SPEC-19 §19.3): ordered lists of existing CLI commands, with retries, timeouts, a lock, logs and
alerts. A job adds no logic: anything it does, an operator can do by hand with the same command.

One launchd agent runs ``quantfund job-tick`` every few minutes; ``tick`` decides which jobs are due in their own
time zone. That keeps time zones and daylight saving out of launchd, and a Mac that was asleep at the scheduled time
runs the job when it wakes.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from quantfund.core.calendar import is_session
from quantfund.core.notify import Notifier, redact, secrets_from
from quantfund.core.persist import Journal

DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
TERMINAL = ("success", "partial", "failed")


class JobConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Step:
    name: str
    cmd: tuple[str, ...]
    needs: tuple[str, ...] = ()
    retries: int = 0
    timeout: float = 3600.0


@dataclass(frozen=True)
class Job:
    name: str
    steps: tuple[Step, ...]
    time: str = "06:30"
    tz: str = "America/New_York"
    days: str = "sessions"  # sessions | daily | mon-fri | weekly:<day>
    expect_by: str | None = None
    after: str | None = None
    enabled: bool = False

    def scheduled_on(self, local_day) -> bool:
        if self.days == "daily":
            return True
        if self.days == "sessions":
            return bool(is_session(str(local_day)))
        if self.days == "mon-fri":
            return local_day.weekday() < 5
        if self.days.startswith("weekly:"):
            return DAYS[local_day.weekday()] == self.days.split(":", 1)[1][:3].lower()
        raise JobConfigError(f"{self.name}: unknown days '{self.days}'")

    def order(self) -> list[Step]:
        """Steps in dependency order (stable: file order among ready steps)."""
        done, out, pending = set(), [], list(self.steps)
        while pending:
            ready = [s for s in pending if set(s.needs) <= done]
            if not ready:
                raise JobConfigError(f"{self.name}: dependency cycle among {[s.name for s in pending]}")
            for s in ready:
                out.append(s)
                done.add(s.name)
                pending.remove(s)
        return out


def _hhmm(v: str, where: str) -> tuple[int, int]:
    try:
        h, m = (int(x) for x in str(v).split(":"))
        assert 0 <= h < 24 and 0 <= m < 60
        return h, m
    except Exception as e:  # noqa: BLE001
        raise JobConfigError(f"{where}: time must be HH:MM, got {v!r}") from e


def load_jobs(path: str | Path, commands: set[str] | None = None) -> dict[str, Job]:
    """Parse and validate the job file. ``commands``: allowed CLI command names (a step is never a shell string)."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    jobs = {}
    for name, j in (raw.get("jobs") or {}).items():
        sched = j.get("schedule") or {}
        steps = []
        for s in j.get("steps") or []:
            argv = tuple(shlex.split(s["cmd"]))
            if not argv:
                raise JobConfigError(f"{name}.{s.get('name')}: empty cmd")
            if argv[0] in ("quantfund", "uv"):
                raise JobConfigError(f"{name}.{s['name']}: cmd is a quantfund sub-command, without 'quantfund'/'uv run'")
            if commands is not None and argv[0] not in commands:
                raise JobConfigError(f"{name}.{s['name']}: unknown quantfund command '{argv[0]}'")
            steps.append(Step(s["name"], argv, tuple(s.get("needs") or ()), int(s.get("retries", 0)),
                              float(s.get("timeout", 3600))))
        names = [s.name for s in steps]
        if len(set(names)) != len(names):
            raise JobConfigError(f"{name}: duplicate step names")
        for s in steps:
            if unknown := set(s.needs) - set(names):
                raise JobConfigError(f"{name}.{s.name}: needs unknown step(s) {sorted(unknown)}")
        job = Job(name, tuple(steps), str(sched.get("time", "06:30")), sched.get("tz", "America/New_York"),
                  sched.get("days", "sessions"), sched.get("expect_by") or j.get("expect_by"), j.get("after"),
                  bool(j.get("enabled", False)))
        _hhmm(job.time, f"{name}.schedule.time")
        if job.expect_by:
            _hhmm(job.expect_by, f"{name}.expect_by")
        ZoneInfo(job.tz)
        job.scheduled_on(datetime(2026, 1, 5).date())  # validates `days`
        job.order()  # validates the DAG
        jobs[name] = job
    for j in jobs.values():
        if j.after and j.after not in jobs:
            raise JobConfigError(f"{j.name}: after unknown job '{j.after}'")
    return jobs


def load_dotenv(path: str | Path) -> dict[str, str]:
    """KEY=VALUE lines of a .env file (no expansion). Used for job subprocesses, which launchd starts without the
    operator's shell environment. Values are never printed."""
    p = Path(path)
    out = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.removeprefix("export ").split("=", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


@dataclass
class StepResult:
    status: str  # success | failed | skipped
    attempts: int = 0
    exit_code: int | None = None
    duration: float = 0.0
    reason: str = ""


Executor = Callable[[tuple[str, ...], float, Mapping[str, str]], tuple[int, str]]


def subprocess_executor(cwd: str | Path) -> Executor:
    """Run ``quantfund <argv>`` in a child process with this interpreter, so a crash cannot take down the runner."""

    def run(argv, timeout, env):
        # plain text for logs and alerts: no colour, no box-drawn tracebacks, no wrapping
        env = {**env, "_TYPER_STANDARD_TRACEBACK": "1", "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "160"}
        try:
            p = subprocess.run([sys.executable, "-c", "import quantfund; quantfund.main()", *argv], cwd=cwd,
                               env=dict(env), capture_output=True, text=True, timeout=timeout)
            return p.returncode, (p.stdout or "") + (p.stderr or "")
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            return -9, out + f"\n[timeout after {timeout:.0f}s: killed]"

    return run


@dataclass
class JobRunner:
    root: Path  # project root (configs/, state/)
    jobs: dict[str, Job]
    executor: Executor
    notifier: Notifier | None = None
    env: dict[str, str] = field(default_factory=dict)
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    backoff: float = 30.0

    @property
    def state(self) -> Path:
        return self.root / "state" / "jobs"

    @property
    def journal(self) -> Journal:
        return Journal(self.state / "runs.jsonl")

    def records(self) -> list[dict]:
        p = self.state / "runs.jsonl"
        return [r["payload"] for r in Journal(p).events("job_run")] if p.exists() else []

    # ------------------------------------------------------------------------------------------------ lock
    def _lock(self, job: str) -> Path | None:
        self.state.mkdir(parents=True, exist_ok=True)
        p = self.state / f"{job}.lock"
        for _ in range(2):
            try:
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return p
            except FileExistsError:
                try:
                    pid = int(p.read_text().strip() or 0)
                    os.kill(pid, 0)  # alive: genuinely running
                    return None
                except (ValueError, ProcessLookupError):
                    p.unlink(missing_ok=True)  # stale lock from a dead process
                except PermissionError:
                    return None
        return None

    # ------------------------------------------------------------------------------------------------ schedule
    def local_now(self, job: Job) -> datetime:
        return self.clock().astimezone(ZoneInfo(job.tz))

    def _attempted_today(self, job: Job, statuses=TERMINAL) -> dict | None:
        today = self.local_now(job).date().isoformat()
        for r in reversed(self.records()):
            if r["job"] == job.name and r.get("local_day") == today and r["status"] in statuses:
                return r
        return None

    def due(self) -> list[str]:
        out = []
        for j in self.jobs.values():
            now = self.local_now(j)
            h, m = _hhmm(j.time, j.name)
            if (j.enabled and j.scheduled_on(now.date()) and (now.hour, now.minute) >= (h, m)
                    and not self._attempted_today(j, TERMINAL + ("skipped",))):
                out.append(j.name)
        return out

    def stale(self) -> list[str]:
        """Enabled jobs scheduled today with no success after their expect_by time (a silence is a failure)."""
        out = []
        for j in self.jobs.values():
            if not (j.enabled and j.expect_by):
                continue
            now = self.local_now(j)
            if j.scheduled_on(now.date()) and (now.hour, now.minute) >= _hhmm(j.expect_by, j.name) \
                    and not self._attempted_today(j, ("success",)):
                out.append(j.name)
        return out

    def tick(self) -> list[dict]:
        return [self.run(name) for name in self.due()]

    # ------------------------------------------------------------------------------------------------ run
    def _record(self, rec: dict) -> dict:
        self.journal.append("job_run", **rec)
        return rec

    def run(self, name: str, force: bool = False, dry_run: bool = False) -> dict:
        job = self.jobs[name]
        now = self.local_now(job)
        run_id = f"{now.strftime('%Y%m%dT%H%M%S')}-{name}-{uuid.uuid4().hex[:4]}"
        base = {"run_id": run_id, "job": name, "local_day": now.date().isoformat(),
                "started_at": self.clock().isoformat()}
        if dry_run:
            return base | {"status": "dry_run", "plan": [{"step": s.name, "cmd": " ".join(s.cmd), "needs": list(s.needs)}
                                                         for s in job.order()]}
        if not force and not job.scheduled_on(now.date()):
            return self._record(base | {"status": "skipped", "reason": f"not a scheduled day ({job.days})",
                                        "ended_at": self.clock().isoformat(), "steps": {}})
        if not force and job.after and not self._after_ok(job):
            rec = self._record(base | {"status": "skipped", "reason": f"'{job.after}' has not succeeded today",
                                       "ended_at": self.clock().isoformat(), "steps": {}})
            self._notify(rec)
            return rec
        lock = self._lock(name)
        if lock is None:
            return base | {"status": "already_running"}
        try:
            results = self._run_steps(job, run_id)
        finally:
            lock.unlink(missing_ok=True)
        oks = sum(r.status == "success" for r in results.values())
        status = "success" if oks == len(results) else ("failed" if oks == 0 else "partial")
        rec = self._record(base | {"status": status, "ended_at": self.clock().isoformat(),
                                   "steps": {k: vars(v) for k, v in results.items()}})
        self._notify(rec)
        return rec

    def _after_ok(self, job: Job) -> bool:
        other = self.jobs[job.after]
        today = self.local_now(other).date().isoformat()
        return any(r["job"] == other.name and r.get("local_day") == today and r["status"] == "success"
                   for r in self.records())

    def _run_steps(self, job: Job, run_id: str) -> dict[str, StepResult]:
        logs = self.state / run_id
        logs.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **self.env}
        secrets = secrets_from(env)
        results: dict[str, StepResult] = {}
        for step in job.order():
            blocked = [n for n in step.needs if results[n].status != "success"]
            if blocked:
                results[step.name] = StepResult("skipped", reason=f"needs {blocked}")
                continue
            res, chunks = StepResult("failed"), []
            t0 = time.monotonic()
            for attempt in range(1, step.retries + 2):
                res.attempts = attempt
                code, out = self.executor(step.cmd, step.timeout, env)
                chunks.append(f"--- attempt {attempt}: quantfund {' '.join(step.cmd)} → exit {code}\n{out}")
                res.exit_code = code
                if code == 0:
                    res.status = "success"
                    break
                if attempt <= step.retries:
                    self.sleep(self.backoff * 2 ** (attempt - 1))
            res.duration = round(time.monotonic() - t0, 3)
            (logs / f"{step.name}.log").write_text(redact("\n".join(chunks), secrets))
            results[step.name] = res
        return results

    def _notify(self, rec: dict) -> None:
        if self.notifier is None:
            return
        steps = rec.get("steps") or {}
        failed = [k for k, v in steps.items() if v["status"] == "failed"]
        lines = [f"{rec['job']}: {rec['status'].upper()} (run {rec['run_id']})"]
        if rec.get("reason"):
            lines.append(rec["reason"])
        lines += [f"  {k}: {v['status']}" + (f" after {v['attempts']} attempts" if v.get("attempts", 0) > 1 else "")
                  for k, v in steps.items()]
        if failed:
            log = self.state / rec["run_id"] / f"{failed[0]}.log"
            if log.exists():
                lines += ["last lines of " + failed[0] + ":", *log.read_text().splitlines()[-5:]]
        self.notifier("\n".join(lines), title=f"quantfund job {rec['job']}",
                      level="info" if rec["status"] == "success" else "error")


# ---------------------------------------------------------------------------------------------------- launchd
LABEL = "com.quantfund.jobs"


def launchd_plist(root: str | Path, program: str | Path, interval_s: int = 300) -> str:
    """One agent: run ``quantfund job-tick`` every ``interval_s`` seconds in the project folder."""
    from xml.sax.saxutils import escape

    root, program = Path(root).resolve(), Path(program).resolve()
    logs = escape(str(root / "state" / "jobs"))
    program, root = escape(str(program)), escape(str(root))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array><string>{program}</string><string>job-tick</string><string>--root</string><string>{root}</string></array>
  <key>WorkingDirectory</key><string>{root}</string>
  <key>StartInterval</key><integer>{interval_s}</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>{logs}/launchd.out.log</string>
  <key>StandardErrorPath</key><string>{logs}/launchd.err.log</string>
</dict>
</plist>
"""
