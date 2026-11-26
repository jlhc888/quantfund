# 02 — Architecture (top-down)

## 2.1 Scope of v1

| Dimension | v1 choice | Why |
|---|---|---|
| Asset class | Liquid equities / ETFs, plus an options pricing & risk module | Simplest PIT data; cross-sectional breadth (IR ≈ IC·√BR) |
| Frequency | Daily bars; decision at close *t*, fill at open *t+1* | Avoids microstructure races (ML4T ch1); costs manageable |
| Style | Cross-sectional long/short or long-only, target-weight based | Breadth; relative series (Bernut) |
| Data | Pluggable adapters: synthetic generator (tests, demos), CSV/Parquet, yfinance (optional extra) | System must run with zero paid data; production swaps the adapter |
| Broker | `Broker` protocol with a `PaperBroker`; IB adapter is a documented extension point | Book guidance (Cookbook ch12–14, ML4T ch25) captured in the interface |
| LLM agents | Typed signal schema + deterministic gate only; no LLM calls in core | "Agents propose, deterministic systems dispose" |

Out of scope for v1 (documented extension points): intraday/LOB data, futures rolls, real broker adapters, feature store, dashboards. (Dashboards were added later as SPEC-16; see the README system diagram.)

## 2.2 Layered view

```
┌──────────────────────────────────────────────────────────────────────────┐
│ L7  OPERATIONS        live.runner · preflight · kill-switch · journal    │
├──────────────────────────────────────────────────────────────────────────┤
│ L6  EXECUTION         orders · OMS state machine · pre-trade risk ·      │
│                       broker protocol · paper broker · reconciliation    │
├──────────────────────────────────────────────────────────────────────────┤
│ L5  RISK              covariance · VaR/CVaR · exposures · limits ·       │
│                       drawdown ladder · stress · drift (PSI)             │
├──────────────────────────────────────────────────────────────────────────┤
│ L4  PORTFOLIO         allocators (EW, inv-vol, ERC, HRP, MVO-LW) ·       │
│                       vol-target · risk_appetite · constraints · Kelly   │
├──────────────────────────────────────────────────────────────────────────┤
│ L3  SIGNALS / MODELS  strategies → scores; ML pipeline (ridge baseline,  │
│                       GBM); agent-signal gate                            │
├──────────────────────────────────────────────────────────────────────────┤
│ L2  FEATURES/LABELS   causal transforms · vol estimators · regimes ·     │
│                       relative series · fracdiff · labels · uniqueness   │
├──────────────────────────────────────────────────────────────────────────┤
│ L1  DATA              schema · store (Parquet+DuckDB) · PIT as_of ·      │
│                       validation · universe · adapters                   │
└──────────────────────────────────────────────────────────────────────────┘
   cross-cutting: research (IC, purged CV, stats, ledger, forensics),
                  backtest engine, costs, metrics, options, monitoring
```

**Dependency rule:** a layer may import only from layers below it and from cross-cutting `core`. `research/` and `backtest/` may import any layer ≤ L5 but nothing imports `research/`. This keeps production code free of research-only dependencies (Hands-On ch17).

## 2.3 The four contracts

Everything in the system is glued together by four data contracts. Getting these right is the whole architecture.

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

```
src/quantfund/
  core/        config (pydantic), types, calendar, hashing, logging
  data/        panel, store, pit, validate, universe, synthetic, adapters/
  features/    transforms, volatility, momentum, regimes, relative, fracdiff
  labels/      forward, triple_barrier, weights
  models/      preprocessing (split-aware), linear, gbm, pipeline
  signals/     strategies (registry of pure score functions), agent_gate
  portfolio/   allocators, sizing, constraints, overlays (vol target, risk_appetite)
  risk/        covariance, measures (VaR/CVaR/DD), exposure, limits, killswitch, stress, drift
  costs/       models (spread, linear, sqrt-impact), capacity
  backtest/    engine, result
  research/    ic, cv (purged walk-forward), stats (PSR/DSR/MinTRL/FDR/bootstrap), ledger, forensics, report
  execution/   orders, oms, pretrade, broker (protocol + paper), reconcile, journal
  options/     bsm, greeks, iv, trees, montecarlo, book
  monitoring/  rolling, alerts
  live/        runner, preflight, state
  cli.py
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
