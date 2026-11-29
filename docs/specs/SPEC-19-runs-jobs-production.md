# SPEC-19 — Run bundles, scheduled jobs and the production pointer

> **Status:** **19a built** (`research/runs.py`, `research/tearsheet_html.py`, CLI `runs-list`, `runs-show`,
> `runs-compare`; `backtest` writes a bundle). **19b** job runner, notifications and housekeeping, **19c** production
> pointer and **19d** dashboard views are specified, not built. Each phase stands alone, in that order.

**Motivation:** every step of the fund exists as a CLI command, but four gaps remain:
- **Nothing runs on its own.** Data refresh, backtest, validation and the daily run all need someone at a terminal.
  A failed step is noticed only if someone looks.
- **A backtest leaves one Markdown file.** `reports/<strategy>_tearsheet.md` is overwritten by the next run. The
  weights, rankings, returns and config that produced a result are not kept together, so two runs cannot be
  compared after the fact.
- **There is no "what is in production".** Approvals say a strategy *may* run at a stage; nothing records *which*
  locked run is live, as a numbered version that can be rolled back.
- **Charts exist only in the dashboard.** There is no shareable equity, drawdown or monthly-return report.

This spec closes them with our own small parts rather than a workflow server, so that the overfitting protections
(ledger, lifecycle, approvals) stay the record. Prefect and MLflow informed the design: named jobs on schedules
with a step graph and retries, and an immutable folder of artifacts per run. MLflow is an optional mirror (§19.5);
Prefect is not used.

## First principles
1. **A run is immutable evidence.** Every backtest writes a new folder that is never edited. It holds everything
   needed to explain the result: config, data hash, code revision, weights, rankings, returns, trades and reports.
   The ledger trial points at it.
2. **Jobs call the CLI; they add no logic.** A job is an ordered list of existing commands. Anything a job does,
   an operator can do by hand with the same command and get the same result. The runner adds only ordering,
   retries, timeouts, a lock, logs and alerts.
3. **A failure is loud, and a silence is a failure.** Every job run ends in a notification. A job that has not
   succeeded by its expected time is reported stale by the dashboard and `quantfund job status`, so a scheduler that
   stopped firing is noticed too.
4. **Production is a pointer, not a copy.** The production version is an append-only journal of
   `{version → run_id, config_hash, lock_id, approval}`. Promotion and rollback append; nothing is rewritten. The
   live loop trades only the config the pointer names.
5. **Housekeeping never deletes evidence.** Pruning skips anything referenced by a ledger trial, a research lock,
   an approval or any production version, past or present.
6. **No secrets leave the machine in an alert.** Notifications carry job names, statuses, counts and run ids, never
   keys, account numbers or file contents.

## 19.1 Run bundles (`research/runs.py`) — phase 19a
`quantfund backtest` writes `runs/<run_id>/`, where `run_id = <UTC yyyymmddThhmmss>-<spec hash[:8]>` and the spec
hash covers config hash, data hash and code revision. Contents:

| file | content |
|---|---|
| `manifest.json` | run id, created_at, strategy, family, config (full) and `config_hash`, `data_hash`, data source, `survivorship_unsafe`, code rev and dirty flag, prereg hash, ledger `trial_id`, eval window, universe filter params, feature names, benchmark |
| `metrics.json` | `performance()` for net, gross and benchmark; PSR, DSR (effective K), MinTRL; cost grid; red flags |
| `returns.parquet` | daily `portfolio`, `gross`, `benchmark`, `turnover`, `costs` |
| `weights.parquet`, `weights_latest.csv` | target weights by date; the last date as CSV |
| `rankings_latest.csv` | last date's scores and ranks, with symbol and entity |
| `trades.parquet` | simulated fills (date, symbol, qty, price, cost, kind) |
| `contributions.csv` | per symbol: Σ held weight × asset return (approximate, before costs) |
| `factor.parquet`, `factor_summary.json` | daily IC and rank autocorrelation; IC summary, decay, quintile means (only when scores exist) |
| `tearsheet.md` | the existing Markdown tear sheet, unchanged |
| `returns_tear_sheet.html`, `factor_tear_sheet.html`, `transactions_tear_sheet.html` | §19.2 |
| `plotly.min.js` | hard-linked from `runs/_static/`, so each bundle opens offline without a second copy on disk |

- Bundles are written to a temporary folder and renamed into place, so a crash never leaves a half bundle.
- `runs/index.jsonl` appends one line per bundle (`run_id, strategy, family, trial_id, created_at, headline
  metrics`).
- The ledger `Trial` gains `run_id`. Existing trials without one stay valid.
- `reports/<strategy>_tearsheet.md` is still written, for compatibility.
- The bundle's deflated Sharpe uses **raw K** (every trial in the family, this one included), because the bundle is
  written before the trial is recorded. Raw K is exact and more conservative than effective K, which the
  `reports/` tear sheet still shows with the cohort section.
- **CLI:** `quantfund runs-list [--strategy]`, `quantfund runs-show <run_id or prefix>`, and `quantfund runs-compare
  <a> <b>`, which shows manifest differences (config keys, data hash, code rev) and the headline metrics side by side.

## 19.2 HTML tear sheets (`research/tearsheet_html.py`) — phase 19a
Built with Plotly from the bundle files only, so any past bundle can be re-rendered. Every page states the
evidence kind (dev backtest or full sample), the eval window and the trial count, as SPEC-16 §16 principle 3
requires.

- **Returns:** equity vs benchmark indexed to 100; drawdown comparison (portfolio and benchmark); monthly-return
  heatmap with a YTD column; rolling 126-day Sharpe; a metrics table, portfolio vs benchmark (CAGR, vol, Sharpe,
  Sortino, Calmar, max drawdown, beta, alpha, IR, hit rate, tail ratio, CVaR95); then the inference, cost-grid and
  red-flag sections of the Markdown tear sheet.
- **Factor:** daily IC and its rolling mean, IC by horizon (decay), quantile return spread, rank autocorrelation
  (signal turnover). Uses `research/ic.py`.
- **Transactions:** turnover, costs paid and break-even cost; trades per month; top contributors and detractors
  (`research/attribution.py`); sector exposure over time when sector data exists.

## 19.3 Job runner (`ops/jobs.py`) — phase 19b
**Job file** `configs/jobs.yaml`:
```yaml
jobs:
  nightly-data:
    schedule: {time: "06:30", tz: "America/New_York", days: sessions}   # sessions | daily | mon-fri | weekly:sat
    expect_by: "07:30"                                                   # stale after this
    steps:
      - {name: refresh, cmd: "provider-fetch --provider equibles --dataset prices --symbols-file configs/universe.txt", retries: 2, timeout: 1800}
      - {name: validate, cmd: "schema --validate", needs: [refresh]}
      - {name: backup, cmd: "ops backup", needs: [validate]}
```
- **Steps:** `cmd` is a `quantfund` sub-command line, never an arbitrary shell string. It runs as a subprocess
  (`uv run quantfund …`) so a crash cannot take down the runner.
  - `needs` forms a DAG; a cycle or unknown name is rejected when the file loads.
  - `retries` uses exponential back-off; `timeout` kills the step.
  - `on_fail: stop` (default) skips every step that depends on it, while independent branches continue.
- **Calendar:** `days: sessions` uses `core/calendar.is_session`. On a non-session the job records `skipped`.
- **Lock:** one run per job at a time (a lock file with PID). A second start exits with `already_running`.
- **Records:**
  - `state/jobs/runs.jsonl` gets one line per job run: `run_id, job, started_at, ended_at, status
    (success | failed | partial | skipped | already_running), per-step {status, attempts, exit_code, duration}`;
  - `state/jobs/<job_run_id>/<step>.log` holds each step's output;
  - logs are scanned for the configured provider keys and redacted before writing.
- **CLI:**
  - `quantfund job run <name> [--dry-run]`: `--dry-run` prints the plan;
  - `quantfund job status`: last run of each job, and stale jobs;
  - `quantfund job list`;
  - `quantfund job install [--write]`: generates macOS launchd agents (one per job) that call `quantfund job run`.
    By default it prints them; `--write` puts them in `~/Library/LaunchAgents` and prints the `launchctl` line for
    the operator to run.

**Default jobs** shipped in `configs/jobs.yaml`, all disabled until the operator enables them:

| job | steps | when |
|---|---|---|
| `nightly-data` | refresh prices → refresh filings (EDGAR / Form 4 / Congress) → `schema --validate` → backup | sessions, after the data vendor's update |
| `nightly-backtest` | backtest the production config (§19.4) → run bundle | after `nightly-data` succeeds |
| `daily-trade` | `brief` → `run-daily` (stage from config) | sessions, before the open |
| `weekly-housekeeping` | `ops prune` → `ops dedupe-raw` → `schema --validate` | Saturday |

A job can depend on another job's success that day (`after: nightly-data`); if that has not succeeded, the job
records `skipped` with the reason.

## 19.4 Notifications and housekeeping (`ops/notify.py`, `ops/housekeeping.py`) — phase 19b
- **`Notifier` channels** (several at once, each failure caught, as `live/runner._notify` already does):
  - `log` (always): `state/notifications.jsonl`;
  - `macos`: a desktop notification;
  - `webhook`: a POST to the URL in `QF_NOTIFY_WEBHOOK` (Slack- and Discord-compatible JSON).

  `run-daily` uses the same notifier, replacing its ad-hoc callable.
- **Message:** job, status, failed step and its last 5 log lines (redacted), run id, duration. Daily trade
  messages keep their current form.
- **`quantfund ops backup`:** a timestamped copy of `state/`, `research/` and the store's current versions to
  `backups/`, with a `SHA256SUMS` file. It keeps the last N (default 14) and verifies the checksums after writing.
- **`quantfund ops prune [--apply]`:** old store versions, run bundles and job logs past retention. It lists by
  default and deletes only with `--apply`. Anything referenced (principle 5) is never a candidate.
- **`quantfund ops dedupe-raw`:** archived raw responses are content-addressed by sha256; duplicates are
  hard-linked, never deleted.

## 19.5 Production pointer (`live/production.py`) — phase 19c
`state/<strategy>/production.jsonl` is hash-chained like the other journals. Each entry: `version` (v1, v2, …),
`run_id`, `config_hash`, `lock_id`, `trial_id`, `approval` (stage, approved_by, expires_at), `promoted_by`,
`promoted_at`, `reason`, `kind` (promote | rollback).

- **`quantfund production promote --run <run_id> --by <name> --reason <text>`** is refused unless:
  - the bundle exists and its `config_hash` equals the config file's;
  - the bundle's trial belongs to a research lock in stage `HOLDOUT_PASSED`;
  - the trial is not `survivorship_unsafe`;
  - the code revision is clean;
  - a valid, unexpired approval exists for the configured stage (SPEC-08 §08.4).
- **`quantfund production rollback --by --reason`** appends a new version that points at the previous version's
  run. A rollback is itself a version, so the history reads straight through.
- **`quantfund production show`** prints the current version and its history.
- **`run-daily`** in PAPER or LIVE refuses to trade when no production version exists or the loaded config hash
  differs from the current version's. It is a preflight check, with the reason in the halt message. SHADOW mode
  logs the mismatch and continues.
- **The dashboard** may show and explain the pointer but never move it. Promotion and rollback stay CLI-only,
  consistent with SPEC-16's loosen/CLI-only classes.
- **Optional MLflow mirror:** when `QF_MLFLOW_URI` is set, each bundle's params, metrics and files are also logged
  to MLflow (extra dependency group `mlflow`). Failure to log is a warning; MLflow is never read back.

## 19.6 Dashboard views (`dashboard/`) — phase 19d
- **Run snapshot** (top of the overview), from the production version's latest bundle or, with none, the latest
  bundle:
  - total return, benchmark return, CAGR, max drawdown and Sharpe, each with its benchmark figure;
  - a line "latest nightly run: production v<n> (run <id>)".
- **Jobs:** last run of each job with per-step status, duration and a link to logs; stale jobs in red.
- **Runs:** list from `runs/index.jsonl`, the tear sheets embedded from the bundle, and a two-run compare.
- **Monthly heatmap** on the strategy page.

Every view reads files only (SPEC-16 principle 2).

## Schema
New entries in `data/schema.py`: `runs/index.jsonl`, run `manifest.json` / `metrics.json` / `returns.parquet` /
`weights.parquet` / `trades.parquet`, `state/jobs/runs.jsonl`, `state/notifications.jsonl` and
`state/<strategy>/production.jsonl`. AC-18.4.2 already fails if any is missing.

## Out of scope
Prefect or any other workflow server; a real broker adapter (its design notes, including FX-aware sizing and
contract-id matching, go in a later spec); calendar, watchlist, AI-brief and market-mood dashboard pages; cloud
scheduling.

## Acceptance criteria
| id | criterion |
|---|---|
| AC-19.1.1 | a backtest writes a complete bundle (every file in §19.1) and the ledger trial's `run_id` points at it; a crash mid-write leaves no folder under `runs/` |
| AC-19.1.2 | the bundle reproduces: re-running with the same config, data and code gives the same spec hash and equal `returns.parquet` |
| AC-19.1.3 | `runs compare` reports a changed config key and a changed data hash between two bundles |
| AC-19.2.1 | the returns tear sheet's monthly heatmap equals monthly compounded returns from `returns.parquet` (to 1e-9), with a YTD column per year |
| AC-19.2.2 | each HTML tear sheet renders offline (no network URLs) and states the evidence kind, eval window and trial count |
| AC-19.3.1 | a step's failure skips its dependants but not independent steps; the job ends `partial`; a DAG cycle is rejected when loading |
| AC-19.3.2 | a step that fails once then succeeds is retried and the job ends `success` with `attempts = 2`; a step past its timeout is killed and fails |
| AC-19.3.3 | a second concurrent run of the same job exits `already_running`; a `sessions` job on a NYSE holiday records `skipped` |
| AC-19.3.4 | step logs and notifications never contain a configured provider key (redaction test with a planted key) |
| AC-19.3.5 | `job status` reports a job stale when it has no success after `expect_by` |
| AC-19.3.6 | `job install` without `--write` writes nothing outside the project |
| AC-19.4.1 | a failing notification channel does not fail the job, and other channels still deliver |
| AC-19.4.2 | `ops backup` verifies its checksums; `ops prune` without `--apply` deletes nothing, and with `--apply` never deletes a version or bundle referenced by a trial, lock, approval or production version |
| AC-19.5.1 | `production promote` is refused for: config-hash mismatch, a lock not `HOLDOUT_PASSED`, a survivorship-unsafe trial, no valid approval |
| AC-19.5.2 | rollback appends a new version pointing at the previous run; the journal's hash chain verifies |
| AC-19.5.3 | `run-daily` in PAPER halts at preflight when the config hash differs from production; SHADOW logs and continues |
| AC-19.6.1 | the run snapshot numbers equal `metrics.json` of the production bundle; building every new view writes nothing |
