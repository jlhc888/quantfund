# SPEC-19 — Run bundles, scheduled jobs and the production pointer

> **Status:** implemented. **19a** run bundles and HTML tear sheets (`research/runs.py`,
> `research/tearsheet_html.py`; CLI `runs-list`, `runs-show`, `runs-compare`). **19b** scheduled jobs,
> notifications and housekeeping (`ops/jobs.py`, `ops/housekeeping.py`, `core/notify.py`, `configs/jobs.yaml`;
> CLI `job-run`, `job-tick`, `job-status`, `job-install`, `notify-test`, `ops-backup`, `ops-prune`,
> `ops-dedupe-raw`). **19c** production pointer (`live/production.py`, `production_version` preflight check; CLI
> `production-promote`, `production-rollback`, `production-show`). **19d** dashboard views (run snapshot, Runs,
> Jobs and Production tabs). Not built: the optional MLflow mirror.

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
    enabled: false                                                       # every shipped job starts disabled
    schedule: {time: "06:30", tz: "America/New_York", days: sessions}   # sessions | daily | mon-fri | weekly:<day>
    expect_by: "08:00"                                                   # stale after this
    steps:
      - {name: refresh, cmd: "data --config configs/momentum.yaml", retries: 2, timeout: 1800}
      - {name: validate, cmd: "schema --validate", needs: [refresh]}
      - {name: backup, cmd: "ops-backup", needs: [validate]}
```
- **Steps:** `cmd` is a `quantfund` sub-command line, never a shell string. Loading rejects a `cmd` that starts with
  `quantfund` or `uv`, and any command name the CLI does not have.
  - Each step runs in a child process with the same interpreter, so a crash cannot take down the runner. Child
    output is plain text (no colour, standard tracebacks), so logs and alerts stay readable.
  - `needs` forms a DAG; a cycle or unknown name is rejected when the file loads.
  - `retries` uses exponential back-off (30 s, 60 s, …); `timeout` kills the step.
  - A failed step skips every step that needs it; independent steps still run.
  - Job status: `success` (every step succeeded), `partial` (some did), `failed` (none did), `skipped` (not a
    scheduled day, or `after` not satisfied), `already_running`.
- **Calendar:** `days: sessions` uses `core/calendar.is_session` on the local date in the job's `tz`. On any other
  day the job records `skipped`. `--force` overrides the day and `after` rules for a manual run.
- **Lock:** one run per job at a time (`state/jobs/<job>.lock` holding the PID). A second start returns
  `already_running`; a lock left by a dead process is taken over.
- **Records:**
  - `state/jobs/runs.jsonl` is a hash-chained journal with one `job_run` event per run: `run_id, job, local_day,
    started_at, ended_at, status, reason`, and per step `{status, attempts, exit_code, duration, reason}`;
  - `state/jobs/<job_run_id>/<step>.log` holds each attempt's output;
  - logs are redacted before writing: every environment value whose name looks like a credential (`KEY`, `TOKEN`,
    `SECRET`, `PASSWORD`, `WEBHOOK`, `USER_AGENT`, `AUTH`) is replaced by `[REDACTED:<name>]`.
- **Environment:** launchd starts jobs without the operator's shell, so the runner reads the project's `.env`
  (`KEY=VALUE` lines) and passes it to the steps only. Values are never printed.
- **Scheduling:** one launchd agent runs `quantfund job-tick` every 5 minutes. `tick` runs each enabled job that is
  due: a scheduled day in the job's own time zone, past its `time`, not yet attempted that day. This keeps time
  zones and daylight saving out of launchd, and a Mac that slept through the scheduled time runs the job on waking.
- **CLI:**
  - `quantfund job-run <name> [--dry-run] [--force]`: `--dry-run` prints the plan; exits 1 unless the job succeeded
    or was skipped;
  - `quantfund job-tick`: run every due job (what launchd calls);
  - `quantfund job-status`: last run of each job, and stale jobs (exits 1 if any is stale);
  - `quantfund job-install [--write] [--interval 300]`: prints the launchd agent. `--write` saves it to
    `~/Library/LaunchAgents/com.quantfund.jobs.plist` and prints the `launchctl bootstrap` line for the operator to
    run; nothing is loaded automatically.

**Default jobs** shipped in `configs/jobs.yaml`, all disabled until the operator enables them:

| job | steps | when (New York) |
|---|---|---|
| `nightly-data` | `data` refresh → `schema --validate` → `ops-backup` | sessions 06:30, stale after 08:00 |
| `nightly-backtest` | `backtest` → run bundle | sessions 07:00, after `nightly-data` |
| `daily-trade` | `brief` → `run-daily` (last close's decision; orders fill at the open) | sessions 07:30, after `nightly-data` |
| `weekly-housekeeping` | `ops-prune --apply` → `ops-dedupe-raw` → `schema --validate` | Saturday 10:00 |

A job can depend on another job's success that day (`after: nightly-data`); if that has not succeeded, the job
records `skipped` with the reason, and a notification is sent.

## 19.4 Notifications and housekeeping (`core/notify.py`, `ops/housekeeping.py`) — phase 19b
- **`Notifier`** lives in `core` so the live runner (L7) and the job runner share it without breaking the layer
  rule. Channels, several at once, each failure caught and recorded, never raised:
  - `log` (always): `state/notifications.jsonl`;
  - `macos`: a desktop notification (`osascript`);
  - `webhook`: a JSON POST to `QF_NOTIFY_WEBHOOK` (`text` for Slack, `content` for Discord).

  `QF_NOTIFY=log,macos,webhook` picks channels; setting `QF_NOTIFY_WEBHOOK` adds `webhook`. `run-daily` now passes
  this notifier to the live runner. `quantfund notify-test` sends a test message on every channel.
- **Message:** job, status, run id, each step's status (and attempts when retried), and the failed step's last 5
  log lines. Everything is redacted again before it leaves the process. Daily trade messages keep their form.
- **`quantfund ops-backup`:** copies `state/`, `research/`, `runs/index.jsonl` and the latest version of every
  store dataset to `backups/<UTC timestamp>/` with a `SHA256SUMS` file. It is written to a temporary folder,
  renamed, verified against the checksums, then only the newest N (default 14) are kept.
- **`quantfund ops-prune [--apply]`:** lists by default; deletes only with `--apply`. Candidates:
  - store versions older than the newest `--keep-versions` (default 10) of each dataset. Store versions are not
    referenced by id anywhere (trials record a data hash), so this count is the protection;
  - run bundles no journal references (a bundle id in any `research/` or `state/` journal is protected, so
    ledger trials and production versions are covered), and unfinished bundle writes. Never a bundle younger than
    a day, because its trial may still be being recorded;
  - job log folders older than `--log-days` (default 30).
- **`quantfund ops-dedupe-raw`:** identical archived raw payloads (`raw.*` attachments and files under `raw/`
  folders) are hard-linked. Every path keeps the same bytes; nothing is deleted.

## 19.5 Production pointer (`live/production.py`) — phase 19c
`<state_dir>/production.jsonl` is hash-chained like the other journals. Each `version` event: `version` (1, 2, …),
`kind` (promote | rollback), `previous` (the version that was current before it, for rollback), `strategy`,
`run_id`, `config_hash`, `trial_id`, `family`, `lock_id`, `approval` (stage, approved_by, expires_at), `by`, `at`,
`reason`; a rollback also records `rolled_back_from` and `restores`.

- **`quantfund production-promote --run <run_id or prefix> --by <name> --reason <text>`** lists every failing
  reason and appends nothing unless:
  - the bundle exists and its `config_hash` equals the config file's;
  - the bundle's trial is the **selected trial** of its family's research lock, and the family is
    `HOLDOUT_PASSED`;
  - neither the bundle nor the trial is `survivorship_unsafe`;
  - the bundle was not produced from uncommitted code, and the working tree is clean now;
  - a current, unexpired approval covers exactly this config hash (and, if the approval names a lock, it is this
    family's lock);
  - the run is not already the current version.
- **`quantfund production-rollback --by --reason [--config-out <path>]`** appends a version that points at the run
  of the version that was current before the current one (`previous`), so repeated rollbacks walk back through
  history instead of flip-flopping. It needs no approval: it only re-points to something approved before. The daily
  run still checks the config hash and the approval, so trading resumes only once the config file and an approval
  match the restored version. `--config-out` writes that version's config (from its bundle) for the operator.
- **`quantfund production-show`** prints every version and whether the config file matches the current one.
- **`run-daily` preflight** gains `production_version`. It applies to LIVE always (real money trades only a
  promoted, holdout-passed run), and to any mode once something has been promoted for that state folder. Paper
  setups therefore keep SPEC-08's rules until their first promotion. No config flag was added, because a new config
  field would change every config hash and invalidate existing locks and approvals. When it applies:
  - PAPER and LIVE halt at preflight if there is no production version or the loaded config hash differs;
  - SHADOW records the mismatch in the check's detail and continues.
- `live` imports nothing from `research`: the lifecycle is passed in, so no new layer exception is needed.
- **The dashboard** may show and explain the pointer but never move it. Promotion and rollback stay CLI-only,
  consistent with SPEC-16's loosen/CLI-only classes.
- **Optional MLflow mirror:** not built. When it is, bundles' params, metrics and files would be logged to MLflow
  when `QF_MLFLOW_URI` is set, and MLflow would never be read back.

## 19.6 Dashboard views (`dashboard/`) — phase 19d
- **Run snapshot** (top of Strategies → Overview), from the production version's bundle or, with none, the
  strategy's latest bundle:
  - total return, benchmark return, CAGR, max drawdown and Sharpe, each with its difference to the benchmark;
  - the source line ("production v<n> · run <id>"), evidence kind, window, saved time, trial, who promoted it and
    whether the config file matches. These are the bundle's recorded numbers, not a recomputation.
- **Strategies → Runs:** the strategy's bundles (production version marked), each bundle's three tear sheets
  embedded on request (plotly.js inlined for Streamlit's iframe), and a two-run compare (metrics, identity and
  config differences).
- **Operations → Jobs:** each job's schedule, last run and status; stale jobs in red; the last run's steps and each
  step's (already redacted) log.
- **Operations → Production:** every version, the current one, and whether the config file matches. Promotion and
  rollback stay CLI-only.
- **Sidebar:** a `production v<n>` chip, green when the config matches, red when it does not.
- The monthly heatmap already exists (Strategies → Calendar and the bundle's returns tear sheet).

Every view reads files only (SPEC-16 principle 2): `dashboard.data.run_snapshot`, `runs_frame`,
`production_state`, `jobs_status` and `job_log` create nothing, take no lock and run nothing.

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
| AC-19.3.5 | `job-status` reports a job stale when it has no success after `expect_by` |
| AC-19.3.6 | `job-install` without `--write` writes nothing |
| AC-19.4.1 | a failing notification channel does not fail the job, and other channels still deliver |
| AC-19.4.2 | `ops-backup` verifies its checksums; `ops-prune` without `--apply` deletes nothing, and with `--apply` never deletes a version or bundle referenced by a trial, lock, approval or production version |
| AC-19.5.1 | `production promote` is refused for: config-hash mismatch, a lock not `HOLDOUT_PASSED`, a survivorship-unsafe trial, no valid approval |
| AC-19.5.2 | rollback appends a new version pointing at the previous run; the journal's hash chain verifies |
| AC-19.5.3 | once a version exists, `run-daily` in PAPER halts at preflight when the config hash differs from it; SHADOW logs and continues |
| AC-19.6.1 | the run snapshot numbers equal `metrics.json` of the production bundle; building every new view writes nothing |
