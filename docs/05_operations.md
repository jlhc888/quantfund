# 05 — Operations runbook

## Daily schedule (UTC; DST-safe — Hands-On ch18)
| time (UTC) | job | command |
|---|---|---|
| 21:15–23:59 | post-close run | `cd <repo> && uv run quantfund run-daily --config configs/live.yaml` |
| next session open | fills arrive → journal + reconcile | (broker adapter; paper broker does this inline) |
| hourly | watchdog: alert if no `decisions.jsonl` entry for the last session by 00:30 UTC | external (separate host) |
| 00:30 and before the open | operator daily brief (read-only; exit 1 if anything needs action) | `uv run quantfund brief --config configs/live.yaml --html reports/brief.html --check` |

Never put `--force` in a scheduled command. Run from repo root (relative paths).

## Daily brief (SPEC-15)
One read-only command ranks everything that needs a human: **ACT** (trading is blocked or wrong), **WATCH** (will
become ACT if ignored), **INFO**, **OK**. Each problem names its next command. It never takes the writer lock or
writes state, so it is safe to run at any time, including from the watchdog host (`--json`, `--check`).
```bash
uv run quantfund brief --config configs/live.yaml --html reports/brief.html
```
Use `--as-of YYYY-MM-DD` to judge a historical/synthetic book against its own last session.

## Dashboard and control panel (SPEC-16)
A local web dashboard over the same sources of truth: strategy analytics (growth vs benchmark with the holdout
marker, risk score, monthly calendar with per-asset day review, leadership map, sector exposure), accounts, research
sweeps from the ledger, the brief, and notes.
```bash
uv sync --extra dashboard
```
```bash
uv run quantfund dashboard --port 8501
```
It binds 127.0.0.1 only (there is no authentication). The control panel **tightens freely** (trip the kill switch,
write `HALT`, revoke an approval: name + reason) and **loosens deliberately** (reset the kill switch, remove `HALT`:
also type the strategy name). Granting approvals and real runs stay CLI-only. Every attempt, including refused ones,
is appended to `<state_dir>/control_audit.jsonl`. Brief preferences can hide INFO/OK topics but never ACT or WATCH.

- SPEC-19 views: run snapshot on Strategies → Overview, Strategies → Runs (tear sheets, compare), Operations → Jobs and Operations → Production. All read-only.

## Run bundles and tear sheets (SPEC-19 §19.1–19.2)
- Every `quantfund backtest` writes `runs/<run_id>/`, an immutable folder: manifest (config, data hash, code
  revision, trial id), metrics, daily returns, weights, rankings, trades, factor diagnostics, and three HTML tear
  sheets (returns, factor, transactions) that open offline. The ledger trial records the `run_id`.
- `quantfund runs-list`, `quantfund runs-show <id or prefix>`, `quantfund runs-compare <a> <b>`.
- To browse in the app's preview pane: the `runs` entry in `.claude/launch.json` serves `runs/` on 127.0.0.1:8765.
- `runs/` is gitignored. Bundles are evidence: do not edit them; a re-run makes a new bundle.

## Production version (SPEC-19 §19.5)
- Promote a run once its family's lock has passed the holdout and a current approval covers the config:
  `quantfund production-promote --config <cfg> --run <run_id> --by <you> --reason "<why>"`. It lists every reason
  it refuses.
- `quantfund production-show --config <cfg>`: every version, and whether the config file matches the current one.
- Undo: `quantfund production-rollback --config <cfg> --by <you> --reason "<why>" --config-out <cfg>` re-points to
  the previous version and writes its config back. Grant an approval for that config before the next run.
- Once a strategy has a production version, `run-daily` in paper or live refuses any other config (shadow logs it).

## Scheduled jobs, alerts and housekeeping (SPEC-19 §19.3–19.4)
- Jobs are in `configs/jobs.yaml`, all disabled until you set `enabled: true`. Each step is a quantfund command.
- Try one: `quantfund job-run nightly-backtest --dry-run`, then without `--dry-run`. Status: `quantfund job-status`.
- Schedule on macOS: `quantfund job-install` prints one launchd agent that runs `job-tick` every 5 minutes;
  `--write` saves it, and you load it with the `launchctl bootstrap` line it prints.
- Alerts: always logged to `state/notifications.jsonl`. Add `QF_NOTIFY=log,macos` and/or `QF_NOTIFY_WEBHOOK=<Slack
  or Discord webhook URL>` to `.env`; check with `quantfund notify-test`. Credentials are redacted from logs and alerts.
- Housekeeping: `quantfund ops-backup` (checksummed, keeps 14), `quantfund ops-prune` (lists; `--apply` deletes,
  never a referenced run bundle), `quantfund ops-dedupe-raw` (hard-links identical raw payloads).
- Job logs: `state/jobs/<job_run_id>/<step>.log`; history: `state/jobs/runs.jsonl`. `backups/` is gitignored.

## Data ingestion (SPEC-09, SPEC-17)
Every fetch archives the exact bytes it was served beside the dataset, and appends rows without rewriting history.
```bash
uv run quantfund secmaster-build --vendor-dir <vendor export> --edgar
```
```bash
uv run quantfund cusip-map --cusips cusips.txt
```
```bash
uv run quantfund edgar-fetch --kind form4 --ciks <issuer CIKs, comma-separated>
```
```bash
uv run quantfund congress-fetch --year 2026
```
```bash
uv run quantfund provider-fetch --provider equibles --dataset insiders --symbols AAPL,MSFT
```
```bash
uv run quantfund provider-fetch --provider fmp --dataset universe --symbols AAPL,MSFT
```
```bash
uv run quantfund schema --validate
```
- `secmaster-build`: ticker history from the vendor's `securities.csv` (it must include delisted companies), CIKs
  and today's tickers cross-checked against EDGAR. Conflicts are printed, never resolved silently.
- `cusip-map`: OpenFIGI (optional key `QF_OPENFIGI_KEY`). Bad check digits are rejected; unmapped CUSIPs are stored
  in `cusip_unmapped`.
- `edgar-fetch`: needs `QF_SEC_USER_AGENT` in `.env` (organisation and contact email; the SEC requires it).
- `congress-fetch`: House PTRs; needs `pdftotext` (`brew install poppler`). Paper-filed PTRs are counted and skipped.
- `provider-fetch` (SPEC-18): FMP (`QF_FMP_KEY`) or Equibles (`QF_EQUIBLES_KEY`) in `.env`. Datasets:
  - FMP: `prices`, `universe`, `profiles`, `fundamentals`, `insiders`, `congress`;
  - Equibles: `prices`, `profiles`, `fundamentals`, `insiders`, `congress`, `short_interest`, `fails_to_deliver`,
    `beneficial_ownership`.

  Every frame is validated against the schema before it is written, and raw responses go to `data_store/raw/<provider>/`
  with keys redacted. Mind the quotas: Equibles' free tier is 100 requests a day, and each page counts.
  For the insider signal prefer Equibles or EDGAR: FMP has no 10b5-1 flag.
- `schema`: the operational data schema; `--validate` checks every stored dataset, `--name <dataset>` shows one.

Backtests on `csv` or `yfinance` prices are stamped `survivorship_unsafe` and can never be locked. Use
`data.source: csv_universe` (a delisting-aware export) for any verdict.

## Documentation
After changing code, docstrings or specs, regenerate the generated docs (`docs/reference/`, `docs/knowledge_graph.*`).
CI should run the `--check` form, which exits 1 when they are stale.
```bash
uv run quantfund docs --check
```

## Promotion workflow (SPEC-08 §08.4, §08.10)
```bash
uv run quantfund replay --config configs/live.yaml --sessions 500      # backtest⇄live parity must be exact
```
```bash
uv run quantfund approve --stage shadow --by <you> --days 90 --config configs/live.yaml
```
```bash
uv run quantfund promotion --stage shadow --backtest-sharpe 0.9 --config configs/live.yaml
```
```bash
uv run quantfund tca --config configs/live.yaml                         # realised vs model cost, η re-estimate
```
```bash
uv run quantfund qualify --config configs/live.yaml                     # must pass before a LIVE approval
```
A LIVE approval requires `--report-sha256` from a passed qualification report. The runner refuses to trade if:
- the approval has expired;
- the config hash has changed since the approval;
- the venue's mode differs from the approved stage;
- (with `governance.require_research_lock`) the research lock is not `HOLDOUT_PASSED`.
- (LIVE always; any mode once a production version exists) the config is not the current production version (SPEC-19 §19.5).

## Data operations (SPEC-09)
```bash
uv run quantfund data --config configs/live.yaml          # fetch, archive raw bytes, validate, cross-check
```
```bash
uv run quantfund data-verify --name prices --csv-dir <dir> # re-derive the dataset from its archived raw payload
```
```bash
uv run quantfund edgar-timing --acceptance 2024-03-08T17:45:00.000Z   # when may a filing first be used?
```
* `data.canaries` (symbol → field → [lo, hi]) are checked in live preflight; review the ranges quarterly.
* `data.secondary_csv_dir` turns on the cross-source check (ERROR ≥ 2%, WARN ≥ 0.5% on corporate-action-free days).
* EDGAR access needs `QF_SEC_USER_AGENT` in `.env` ("Org name contact@org"); never commit it. The client caps
  itself at ≤ 10 requests/s and honours `Retry-After`.
```bash
uv run quantfund edgar-fetch --kind fundamentals --ciks 320193,789019            # companyfacts + acceptance times
```
```bash
uv run quantfund edgar-fetch --kind form4 --ciks 320193 --since 2015-01-01        # insider filings about an issuer
```
```bash
uv run quantfund edgar-fetch --kind 13f --ciks 1067983 --since 2015-01-01         # a filer's 13F-HR books
```
Datasets are appended (never rewritten) to `data_store/` and every raw response is kept in `data_store/raw/edgar/`.
Set `data.facts: store` in a config to let strategies read them.

## LLM agents (SPEC-13)
* Agents only PROPOSE scores (or downgrade-only risk flags); they never size, trade or see risk limits.
* Register each model's training cutoff in `configs/agents/models.yaml`. An agent is evaluated, locked, approved
  or promoted only on dates strictly after it; an unregistered model is treated as contaminated.
* Prompt records (every prompt, answer, parse error, tokens and dollars) are an append-only audit log; backtests
  replay them instead of re-asking the model. Set a daily `Budget`; when it is spent, items abstain.
* Live use needs `uv add anthropic` and an Anthropic credential; the read-only MCP tool server needs `uv add mcp`.

## Kill switch
| level | effect | who resets |
|---|---|---|
| PAUSE_SIGNALS | no new targets; existing orders may complete | PM |
| CANCEL_ORDERS | cancel all working orders, keep positions | PM + Risk |
| FLATTEN | only position-reducing orders allowed; runner generates flatten orders | Risk + CIO |
| SHUTDOWN | runner exits before preflight | CIO |

```bash
uv run quantfund kill --level FLATTEN --reason "..."     # trip (latched, persisted)
uv run quantfund kill-reset --operator jon --reason "..."  # reset (audited)
uv run quantfund status                                   # state, last decision, latch
```

## Drawdown ladder (defaults; calibrate to strategy vol)
−5% WATCH · −10% REDUCE gross ×0.5 · −15% NO_NEW_RISK · −20% HALT/FLATTEN. Mechanical rules can lock in losses (ML4T ch19 "drawdown-rule paradox"): a human reviews every REDUCE+ event within one session, with context (VIX, cross-asset confirmation).

## Incident response (ML4T ch26)
1. Acknowledge alert. 2. Secure: trip kill switch at the needed level. 3. Classify: **technical** (same inputs → different outputs: fix the bug) vs **statistical** (market changed / overfit: retrain/redesign/retire) vs **market** event. 4. Resume only when components healthy, data validated, root cause known; restart at reduced size or in shadow. 5. Overrides are logged (who/when/why), time-limited, reviewed.

## Market desk and system status (SPEC-21)
- `quantfund market-snapshot` fetches the desk's data (Yahoo Finance prices, news and option chains; Finviz Elite
  screens with `QF_FINVIZ_TOKEN`) into `data_store/`. The dashboard only reads it. Coverage is in
  `configs/market.yaml`; the watchlist (Desk page) is added automatically.
- `quantfund status-check` makes one cheap request per configured provider and connects to each configured broker;
  the Status page shows the result next to the passive view (configured, last success, freshness).
- Jobs `market-snapshot` (17:15 ET daily) and `status-check` (06:00 ET) are in `configs/jobs.yaml`, disabled.
- Dashboard pages: Desk (market), Overview (every strategy; click a row for its details), Strategies, Accounts (per
  broker and combined, with rolling beta), Operations, Research, Status, Notes.
- The fear and greed panel is our composite of six CNN-style components, not CNN's index.

## Real brokers (SPEC-20)
- Add a venue to a strategy config:
  ```yaml
  execution:
    venue: {broker: alpaca, mode: paper, account: PA123}   # or ib / moomoo (moomoo needs open_style: after_open)
  ```
  Credentials go in `.env` (see `.env.example`). Setting a venue changes the config hash, so grant a new approval.
- Install a broker's library only when you use it: `uv sync --extra ib` or `uv sync --extra moomoo` (Alpaca needs
  none). IB needs IB Gateway (under IBC) running and logged in; moomoo needs OpenD running and logged in.
- `quantfund venue-check --config <cfg>`: read-only connection, identity and account check. Run it first.
- `quantfund venue-qualify --config <cfg>`: map the universe to the broker's instruments; refusals are listed.
- `quantfund run-daily --config <cfg>` then trades through the broker. moomoo runs after the open
  (`daily-trade-after-open` job, 09:31 ET) because it has no market-on-open order.
- `quantfund venue-reconcile --config <cfg>`: the previous session's fills and positions against the broker's own
  record (IB: Flex statement); breaks are journalled and alerted. The `venue-reconcile` job runs it after `daily-trade`.

## Going live with a real broker (extension checklist)
SPEC-20 specifies the adapters (Interactive Brokers, Alpaca, moomoo) that implement this checklist.
* Implement `Broker` for IB (`ib_async`): IB Gateway (headless), ports 4001 live / 4002 paper, unique clientId per process, `nextValidId`, heartbeat via `reqCurrentTime`, reconnect with exponential backoff, re-subscribe, and **reconcile open orders, executions, positions and account before resuming**.
* Persist `client_order_id` before submit; on restart query broker before retry.
* Regulatory: PDT rule ($25k), locate/borrow before short sale, SSR/uptick, MiFID II Art. 17 if applicable.
* Secrets in `.env` (gitignored; `.env.example` committed). Read-only deploy key on the server. Exact pins (`uv.lock`).
* Before real capital: second data source cross-check, download retries, independent watchdog, a human reading logs.
