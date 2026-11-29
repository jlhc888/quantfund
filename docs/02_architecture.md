# 02 — Architecture (top-down)

## 2.1 Scope (current)

The system started as v1 (SPEC-01…07) and was extended in phases 0–9 (SPEC-08…17; see
[07_improvement_plan.md](07_improvement_plan.md) §7.5). This table is the scope as built.

| Dimension | Choice | Why |
|---|---|---|
| Asset class | Liquid US equities / ETFs; an options pricing, surface and stochastic-vol module | Simplest PIT data; cross-sectional breadth (IR ≈ IC·√BR) |
| Frequency | Daily bars; decision at close *t*, fill at open *t+1* | Avoids microstructure races (ML4T ch1); costs manageable |
| Style | Cross-sectional long/short or long-only, target-weight based | Breadth; relative series (Bernut) |
| Data | Three-stage fetchers with a raw archive: synthetic, CSV, delisting-aware CSV universe, yfinance; SEC EDGAR (XBRL, Form 4, 13F); House PTRs; OpenFIGI; paid providers FMP and Equibles (SPEC-18) | Runs offline by default; every dataset can be re-derived from the archived bytes |
| Data schema | One registry of every dataset and state file (`data/schema.py`); fetchers validate before writing; generated [reference/data_schema.md](reference/data_schema.md) | The database is documented by the code that writes it |
| Identifiers | Point-in-time security master (ticker, exch_ticker, CIK, CUSIP, FIGI with validity intervals) | Tickers are reused and firms die; joins must be as of the date |
| Research | Preregistration, dev window, ledger of every trial, effective-K deflation, PBO, one-shot holdout lock | Selection bias is the main way a backtest lies |
| Risk | Factor risk model, limits, event rules, latched kill switch, HALT file | Bound the harm before trying to add alpha |
| Broker | `Broker` protocol, paper and fault-injecting venues, contract suite; a real broker adapter is still an extension point | Live trading only after paper qualification |
| LLM agents | Gated research signals (score or downgrade only), contamination rule enforced | "Agents propose, deterministic systems dispose" |
| Operator surface | CLI, daily brief, local dashboard and audited control panel | One place to see what needs a human |

Still out of scope: intraday/LOB data, futures rolls, a real broker adapter, a feature store, an orchestrator /
scheduler with run history, notifications.

## 2.2 Layered view

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ OPERATOR   cli · daily brief · dashboard + audited control panel · docs      │
├──────────────────────────────────────────────────────────────────────────────┤
│ L7  LIVE         runner (calendar gate, writer lock, preflight) · governance │
│                  (expiring approvals) · parity replay · qualification drills │
├──────────────────────────────────────────────────────────────────────────────┤
│ L6  EXECUTION    orders (C4) · OMS · pre-trade basket checks with working-   │
│                  order reservations · broker protocol + contract suite ·     │
│                  paper/faulty venues · reconciliation · TCA · intent journal │
├──────────────────────────────────────────────────────────────────────────────┤
│ L5  RISK         factor risk model · covariance · VaR/CVaR · exposures ·     │
│                  limits · event rules → latched kill switch · stress · PSI   │
├──────────────────────────────────────────────────────────────────────────────┤
│ L4  PORTFOLIO    allocators · CVaR/CDaR LP · risk budgets · NCO/HERC · BL ·  │
│                  constraints · no-trade band · overlays · risk flags · Kelly │
├──────────────────────────────────────────────────────────────────────────────┤
│ L3  ALPHA / ML   strategy registry → C2 scores · walk-forward ridge/GBM ·    │
│     AGENTS       gated LLM signals (score or downgrade only)                 │
├──────────────────────────────────────────────────────────────────────────────┤
│ L2  FEATURES     causal transforms · vol · momentum · regimes · fracdiff ·   │
│     LABELS       fundamentals · insiders · ownership · congress · VRP        │
├──────────────────────────────────────────────────────────────────────────────┤
│ L1  DATA         C1 panel · C1b reference · C5 facts · security master ·     │
│                  three-stage fetchers + raw archive · validators · store     │
└──────────────────────────────────────────────────────────────────────────────┘
   core:          config + hash · calendar · hashing · persist · model registry
   cross-cutting: research integrity (G1, G2b, ledger, DSR/PBO, lock/holdout),
                  backtest engine, costs, options; composition root pipeline.py
```

**Dependency rule:** a layer may import only from layers below it and from cross-cutting `core`. `research/` and `backtest/` may import any layer ≤ L5 but nothing imports `research/`. This keeps production code free of research-only dependencies (Hands-On ch17).

Layers added since v1: `agents/` (L3, imports only `core` and L1–L2), `dashboard/` (operator surface), the
composition root `pipeline.py` (wires strategy → construction → backtest for both research and live), and
`devtools/` (leak linter, doc generator).

**Accepted exceptions** (the generated [reference/dependencies.md](reference/dependencies.md) lists every import that
breaks the rule as written, so each one is a decision, not an accident):

| import | why it is accepted |
|---|---|
| `core.config` → `risk.limits` | `RiskLimits` is part of the typed config; it is a plain pydantic model with no behaviour |
| `portfolio.*` → `risk.covariance`, `risk.limits` | construction needs a covariance estimator and caps; risk sits beside portfolio, not above it |
| `models.pipeline`, `signals.strategies` → `research.cv` | walk-forward ML needs the purged splitters; `research.cv` has no research-only dependencies |
| `live.brief` → `research.lifecycle` | the brief reports each family's lifecycle state (read-only) |

For pictures of each layer see [08_system_diagrams.md](08_system_diagrams.md).

## 2.3 The contracts

Everything in the system is glued together by these data contracts (C1–C4 from v1; C1b and C5 added in SPEC-09). Getting these right is the whole architecture.

### C1 — Panel (market data)
Long-format table, one row per `(date, symbol)`:

| column | type | meaning |
|---|---|---|
| `date` | date | session date (exchange calendar) |
| `symbol` | str | permanent identifier |
| `open, high, low, close` | float | **raw** prices |
| `adj_close` | float | split/dividend-adjusted close |
| `adj_factor` | float | `adj_close / close` (apply to OHLC for adjusted bars) |
| `volume` | float | shares |
| `available_at` | datetime (UTC) | when this bar became knowable |

Internally we also use the **wide view**: `DataFrame[date × symbol]` per field. `quantfund.data.panel.Panel` provides both views and guarantees sorted, unique `(date, symbol)`.

### C2 — Scores (signals)
`DataFrame[date × symbol]` of floats. Row *t* uses only information with `available_at ≤ close of t`. NaN = no opinion. Higher = more attractive. Scores are *not* weights.

### C3 — Target weights
`DataFrame[date × symbol]` of floats, fraction of NAV. Row *t* is the portfolio we want to hold **after trading at the open of t+1**. Invariants: finite, `Σ|w| ≤ gross_max`, `|w_i| ≤ w_max`. Long-only strategies have `w ≥ 0`. This is the single interface between research and trading; the backtest engine and the live runner both consume it.

### C4 — Orders / fills
`Order(client_order_id, symbol, side, qty, order_type, limit_price, strategy, decision_time)` and `Fill(client_order_id, symbol, qty, price, commission, time)`. `client_order_id` is deterministic: `hash(strategy, symbol, decision_date, version)` → idempotent retries (ML4T ch25).

### C1b — Reference data, C5 — Facts, and the security master (SPEC-09, SPEC-17)
- **C1b reference data** (`data/reference.py`): sector, industry and shares outstanding per entity with validity
  intervals and `available_at`; `value_on(field, dates)` returns what was known on each date.
- **C5 FactTable** (`data/facts.py`): bitemporal facts. Key `(entity, field, period_start, period_end, doc_id)`;
  each row has `available_at` (EDGAR acceptance) and amendments are new rows, never overwrites.
  `FactTable.as_of(t)` is the only way to read it.
- **Security master** (`data/secmaster.py`): `(entity, id_type, id_value, valid_from, valid_to)` for `ticker` (the
  panel symbol, unique for all time), `exch_ticker` (as traded on a date, reusable), `cik`, `cusip`, `figi`. No
  two entities may hold one identifier at the same time. Every join goes through `resolve(id_type, value, on)`.
- **Facts bundle** (`panel.facts`): named non-price datasets (fundamentals, form4, holdings13f, congress), each
  filtered by `as_of` together with the panel.

## 2.4 Data flow — research

```
adapter.fetch ─► validate ─► store (Parquet, versioned) ─► Panel.as_of(t)
      │
      ▼
features (causal) ──► labels (fwd returns / triple barrier, + uniqueness weights)
      │                       │
      ▼                       ▼
univariate triage: IC, ICIR, decay, sign-consistency, BH-FDR   ──► ledger
      │
      ▼
model fit in PurgedWalkForward folds (ridge baseline first, GBM second)
      │
      ▼
scores (OOS only) ─► portfolio construction ─► target weights
      │
      ▼
backtest engine (next-open fills, costs, cash, lots) ─► returns, trades
      │
      ▼
metrics + forensics + PSR/DSR + cost grid + regime slices ─► ledger ─► promotion gate
```

## 2.5 Data flow — production (daily, after close)

```
scheduler (21:15–23:59 UTC) ─► runner
  1. calendar gate (trading day?)          ── no  ─► exit 0
  2. idempotency gate (date logged?)       ── yes ─► exit 0
  3. preflight (data fresh+valid, broker connected, state reconciles,
     kill-switch latch clear, config hash matches)   ── fail ─► HALT + alert
  4. load Panel.as_of(today) ─► SAME strategy function as backtest ─► targets
  5. risk overlay (risk_appetite, vol-target, limits)  ─► final targets
  6. targets − broker positions ─► orders (lot-rounded, round-down)
  7. pre-trade risk checks (per-order, per-name, gross/net, restricted)
  8. --dry-run? print & log, stop.   else submit via Broker
  9. log decision (inputs, targets, orders, versions) BEFORE notifying
 10. notify (failure never loses the log)
next morning: fills ─► journal (matched/missed/override, FIFO lots) ─► reconcile
```

## 2.6 Package layout

The full, generated module reference (purpose, specs, public API, users, tests) is
[reference/codebase.md](reference/codebase.md). In short:

```
src/quantfund/
  core/        config (pydantic) + config hash, calendar, hashing, persist (atomic JSON, writer lock,
               hash-chained journal), model_registry (LLM training cutoffs)
  data/        panel (C1), store, validate, universe, synthetic + synthetic_facts, facts (C5), reference (C1b),
               secmaster + secmaster_build, fundamentals, insiders, holdings13f, congress, edgar_ingest, evidence,
               adapters/ (base three-stage fetchers, csv, csv_universe, yfinance, sec, openfigi),
               providers/ (http client, fmp, equibles, prices rebuild, ingest), schema (dataset registry)
  features/    transforms, volatility, momentum, regimes, relative, fracdiff, fundamental, congress, options (VRP)
  labels/      forward returns, triple barrier, uniqueness weights
  models/      preprocessing (split-aware), linear, gbm, pipeline (walk-forward), expected_returns
  signals/     strategies (registry of pure score functions), agent_gate (re-export)
  agents/      schema, llm, snapshot, cache, runner, grounding, gate, memory, mandate, tools (MCP), strategy
  portfolio/   construction, allocators, optim (CVaR/CDaR/risk budgets), hierarchical (NCO/HERC), constraints,
               hygiene (no-trade band), overlays (risk appetite, vol target, risk flags), sizing, sleeves
  risk/        factor_model, covariance, measures, exposure, limits, rules, killswitch, stress, drift
  costs/       models (spread + commission + square-root impact)
  backtest/    engine (next-open, decision-close sizing, ADV cap, delisting returns), metrics
  research/    ic, cv (purged), stats, selection (DSR/PBO/RC/SPA), ledger, lifecycle, lineage, attribution (G2b),
               forensics, report
  execution/   orders (C4), oms, pretrade, broker (protocol + paper/faulty venues), contract, reconcile, journal, tca
  live/        runner, governance (approvals), replay (parity), qualify, brief
  options/     bsm, iv, trees, montecarlo, book, forward, surface, cf, variance, greeks_harness
  dashboard/   data (read-only views), controls (audited), app (Streamlit)
  devtools/    leaklint, docgen
  ops/         scheduled jobs (job-tick under launchd), backup, prune, raw dedupe, system status
  execution/venues/  broker adapters: shared VenueAdapter + IB, Alpaca, moomoo transports, fakes, reconciliation
  pipeline.py  composition root
  cli.py       `quantfund …` (27 commands)
```

## 2.7 Key design decisions (ADR summary)

| # | Decision | Alternatives rejected | Source |
|---|---|---|---|
| ADR-1 | Own event-driven daily engine instead of VectorBT/Zipline | Zipline/Backtrader unmaintained; vectorised engines hide semantics (same-bar fills, cash) | Hands-On ch8; ML4T ch16 |
| ADR-2 | Pandas + NumPy core, DuckDB for storage queries; Polars optional | Polars-only — fewer users, sklearn integration | Cookbook ch3; ML4T ch2 |
| ADR-3 | Target weights as the research/production contract | Signals→orders directly | Hands-On ch13; Cookbook ch14 |
| ADR-4 | Ridge is the mandatory baseline; sklearn HistGradientBoosting as default GBM; LightGBM optional | Deep nets by default | ML4T ch11–13, ch20 |
| ADR-5 | Equal-weight & inverse-vol are default allocators; MVO only with Ledoit-Wolf + caps | Unconstrained MVO | Bernut ch9; ML4T ch17 |
| ADR-6 | Drawdown-driven `risk_appetite` as the gross-exposure master control | Pure vol targeting | Bernut ch8–9 |
| ADR-7 | Square-root impact + half-spread + commission cost model, in bps of notional | Per-share costs on adjusted history | ML4T ch18 |
| ADR-8 | Fail-closed preflight & latched kill switch persisted to disk | In-memory flags | ML4T ch25–26 |
| ADR-9 | LLM agents emit `AgentSignal` (Pydantic) proposals only; no execution tools | Agent-driven trading | AI Agents ch8, ch12; ML4T ch24 |
| ADR-10 | Synthetic regime-switching data generator for tests & demos | Downloading data in tests | ML4T ch5; Bernut ch9 |
| ADR-11 | Every vendor dataset is fetched in three stages with the raw bytes archived | Fetch-and-transform in one step | OpenBB TET; SPEC-09 §09.4 |
| ADR-12 | Facts are bitemporal and timed from acceptance (EDGAR) or the session after filing (House) | Dating by period end or trade date | SPEC-09, SPEC-17 |
| ADR-13 | Every backtest is a ledger trial; one lock and one holdout per family | Ad-hoc comparison of best runs | SPEC-11 |
| ADR-14 | Factor risk model built in-house (joint WLS, sector sum-to-zero) | Vendor model / two-step estimation | SPEC-10 |
| ADR-15 | Dashboard is read-only except audited controls that tighten freely and loosen deliberately | Trading from the UI | SPEC-16 |
| ADR-16 | Generated docs (codebase reference, traceability, knowledge graph) with a staleness test | Hand-maintained module docs | this doc §2.6 |
| ADR-17 | Paid providers sit behind our own parsers; raw prices rebuilt from split-adjusted bars, split adjustment detected per split; keys only in headers and redacted from archives | Using vendor fields as-is | SPEC-18 |
| ADR-18 | A schema registry is the single description of every dataset; writes are validated against it | Implicit schemas in each module | SPEC-18 §18.4 |
| ADR-19 | Every backtest writes an immutable run bundle; jobs are lists of CLI commands run by one launchd tick, with the notifier in `core` | Prefect / MLflow as the record; one launchd agent per job | SPEC-19 |
| ADR-20 | One `VenueAdapter` holds every broker rule; each venue is a thin transport with an in-process fake; Alpaca over plain HTTPS, IB via `ib_async`, moomoo via `moomoo-api`, both optional | Omega; one adapter per broker with duplicated rules | SPEC-20 |
