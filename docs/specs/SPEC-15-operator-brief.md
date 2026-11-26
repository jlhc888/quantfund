# SPEC-15 — Operator daily brief

> **Status:** implemented (`live/brief.py`, CLI `quantfund brief`).

**Motivation:** every operational fact already exists — journal, kill switch, approvals, reconciliation, risk-rule
breaches, TCA, research lifecycle — but each sits behind a different command. An operator who must remember to run
six commands will eventually skip one. The brief turns all of it into **one ranked list of what needs a human now**.

## First principles
1. **Read-only.** The brief never takes the writer lock, never appends to a journal, never touches a broker. It can
   run while `run-daily` is running, from a watchdog host, or by hand at 3 a.m. without changing anything.
2. **Derive, don't store.** Every item is recomputed from the source of truth (journals, latched files, ledger). There
   is no "brief state" that could drift from reality.
3. **Fail loud.** A check that cannot be evaluated (corrupt journal, unreadable file) is itself an ACT item, never a
   silent skip.
4. **Every problem names its next command.** Detect → review → decide only works if the decision is one step away.
5. **Rank by consequence, not by subsystem.** ACT (trading is blocked or wrong) › WATCH (will become ACT if ignored)
   › INFO (context) › OK (checked and fine — listed so silence is never mistaken for health).

## 15.1 Model
```python
class Severity(IntEnum): OK = 0; INFO = 1; WATCH = 2; ACT = 3

@dataclass
class BriefItem:
    severity: Severity
    area: str        # system | run | orders | risk | governance | research | costs | data | book
    title: str       # one line, plain words
    detail: str = ""
    command: str = ""   # the suggested next CLI command, if any

@dataclass
class Brief:
    as_of: date; generated_at: datetime; strategy: str; config_hash: str
    kpis: dict            # nav, day_pnl, day_ret, drawdown, sessions, working_orders, positions, gross, net
    equity: pd.Series     # from run_completed
    items: list[BriefItem]  # sorted by severity desc, then area
    worst -> Severity; counts -> {name: n}; to_dict() -> JSON-safe

def build_brief(cfg, now: datetime | None = None, panel: Panel | None = None,
                as_of: date | None = None, qualification_path: str | None = None) -> Brief
```

## 15.2 Checks
| area | condition | severity |
|---|---|---|
| system | `HALT` sentinel present | ACT |
| system | journal / approvals journal / kill-switch latch fails validation | ACT |
| system | kill switch latched (any level) | ACT (`kill-reset`) |
| run | no completed run yet | INFO |
| run | last completed run is older than the expected session (missed sessions) | ACT |
| run | a run halted after the last completed run (reason shown) | ACT |
| orders | order intent without a result, or an `order_unknown` not resolved | ACT |
| orders | broker contract violation within the last 20 sessions | ACT |
| orders | rejects in the last completed run | WATCH |
| orders | orders still working (count) | INFO |
| risk | reconciliation break after the last completed run | ACT; within 20 sessions: WATCH |
| risk | risk-rule breach since the last completed run; dry-run breach within 5 sessions | ACT / WATCH |
| risk | drawdown ≤ −10% | ACT; ≤ −5% WATCH (runbook ladder) |
| risk | last day return ≤ ½ × daily-loss rule | WATCH |
| governance | approval required and missing / expired / config hash changed | ACT |
| governance | approval expires within 14 days | WATCH |
| governance | forward sessions completed vs the 60 needed for promotion | INFO |
| governance | qualification report exists: passed and same config hash → OK, else WATCH | OK / WATCH |
| research | `require_research_lock` and family not `HOLDOUT_PASSED` | ACT |
| research | family `HOLDOUT_FAILED` | WATCH ("do not promote") |
| research | family `LOCKED` (holdout pending) / `DEVELOPMENT` | INFO |
| costs | TCA says recalibrate (≥20 fills and realised/model ∉ [0.67, 1.5]) | WATCH |
| data | latest bar older than the expected session (only when a panel is given) | ACT |
| book | positions, gross and net exposure, largest weight (needs prices) | INFO; largest weight > `limits.max_weight` → WATCH |

**Expected session.** At time `now`, the latest session whose post-close run should be done is today if today is a
session and `now ≥ close + 3 h` (the 00:30 UTC watchdog in the runbook), else the previous session. `--as-of`
overrides it (for historical / synthetic data).

## 15.3 Outputs (CLI `quantfund brief`)
* Terminal: header + KPI line, **action queue** (ACT, WATCH, each with its command), then context (INFO) and the
  checked-OK list.
* `--html PATH`: one self-contained file (no external assets), light/dark, with an equity sparkline.
* `--json`: the `to_dict()` payload for a watchdog.
* `--check`: exit code 1 when any ACT item exists (for cron / an external watchdog).
* `--no-data`: skip loading market data (no data-freshness, TCA or exposure checks).

## Acceptance criteria
* **AC-15.1** Building a brief leaves every file in the state directory byte-identical.
* **AC-15.2** A clean, recently-run book yields no ACT items; worst severity ≤ INFO.
* **AC-15.3** Each of: kill switch latched, HALT file, halted run, unresolved intent, recon break, missing approval
  under `require_approval`, missed sessions — produces an ACT item with a non-empty `command`.
* **AC-15.4** A corrupted journal produces an ACT item instead of an exception.
* **AC-15.5** A dry-run rule breach yields WATCH, never ACT.
* **AC-15.6** `--check` exits 1 iff an ACT item exists; the HTML output contains no external URLs.
