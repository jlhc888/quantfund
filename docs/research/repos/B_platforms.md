# Group B — Platforms, frameworks and live-trading engines

Repos reviewed (shallow clones, read-only, no code executed): qlib, StockSharp, investing-algorithm-framework, QuantHedgeFund, Hedge_Fund_Algo, live (ml4t-live), rust-finance, eiten, Hedgefund (Vibe-Trading), QuantDinger, openquant, FinWorld.

Focus: data layer and expression engine, experiment management, backtest and exchange semantics, broker and order-routing abstractions, risk engines, shadow mode, state persistence and recovery, scheduling and deployment. The question I am answering is which concrete interfaces our `Broker` protocol, OMS, live runner and backtester should adopt.

Paths below are relative to `scratchpad/forks/<repo>/`. Our own code is cited as `quantfund/...` (under `src/quantfund`).

---

## 0. Gaps found in our current implementation

Comparing these repos with our L6/L7 code surfaced concrete defects. They drive the proposals in §3.

1. **Submit-then-log ordering.** `quantfund/live/runner.py` calls `broker.submit(o)` for every accepted order. Only after that does it write `positions.json`, `equity.jsonl` and the decision record. If the process dies mid-loop, some orders are at the broker with no local record. The next run sees no decision for the date and re-runs. Deterministic `client_order_id`s save us with `PaperBroker`, which keeps a `_seen` set. A real broker would only save us if the adapter queries by client id before resubmitting, and the protocol does not require that.
2. **Non-atomic state writes.** `PaperBroker._save`, `StateStore.save_positions` and the kill-switch file all use `Path.write_text`. A crash mid-write leaves a truncated JSON file. Nothing stops two runner processes (cron overlap, or a manual run during a scheduled one) from writing the same state.
3. **Reconciliation will break on the first real broker.** Preflight compares *last persisted positions* with *broker positions now*. With a real broker the runner submits after the close (MOO / next-open orders) and saves `broker.positions()` immediately, which are still pre-fill. The fills land at the next open, so the next evening's preflight sees a mismatch on every traded name and halts. The paper broker hides this because it fills instantly. Reconciliation has to be *expected position = persisted + journaled fills since*, plus a check of open orders.
4. **The Broker protocol is too thin for a real venue.** It has no connect/disconnect, no account identity check (paper vs live), no capability declaration, no `get_order(client_order_id)`, no `fills(since)`, no account snapshot, no order status. The OMS state machine (`quantfund/execution/oms.py`) exists but the runner does not use it.
5. **Pre-trade checks ignore pending orders.** `check_orders` builds post-trade exposure from current positions plus the new basket. Working orders from an earlier run (or a partially filled order) are not reserved against the limits.
6. **No shadow mode.** `dry_run` prints and stops. Nothing runs the strategy forward against a virtual book, so there is no shadow track record to judge promotion on.
7. **No participation cap in the backtester.** `quantfund/backtest/engine.py` charges square-root impact but fills 100% of any order, even one that is several times ADV. Capacity results are therefore optimistic.
8. **No live-vs-backtest parity test and no implementation-shortfall report.** `monitoring` has a realization ratio but no per-fill slippage attribution.

---

## 1. Group summary

| Repo | What it is | Quality (1-5) | Verdict | Best idea in one line |
|---|---|---|---|---|
| **live** (ml4t-live) | Async live runtime for ML4T strategies: SafeBroker risk wrapper, IB/Alpaca adapters, shadow mode, secure persistence | **5** | **Adopt ideas (primary reference for L6/L7)** | Record a submission *intent* durably before each broker call, keep state in atomic, generation-counted, checksummed files, and refuse to start on reconciliation mismatch |
| **qlib** | Microsoft's quant research platform: binary columnar store, expression engine, nested executors, Exchange simulator, MLflow recorder, online rolling manager | **4** | **Adopt ideas** | Expressions report their look-back/look-ahead window, so causality can be checked statically and the label/feature distinction is machine-checkable |
| **StockSharp** | Mature C# trading platform with 100+ connectors on a message-adapter pipeline, plus risk rules, emulator and matching engine | **4** | **Reference (ideas only)** | Broker access as a chain of decorator adapters (risk → commission → heartbeat/reconnect → offline queue → venue), with risk rules mapped to actions |
| **Hedgefund** (Vibe-Trading) | LLM trading-agent platform with a multi-market backtester, a live "mandate" gate and an append-only fsynced audit ledger | **3.5** | **Adopt ideas** | Live orders run under an expiring, versioned *mandate*; every allow or deny goes to a redacted, fsynced, hash-chained compliance ledger |
| **QuantDinger** | Self-hosted "AI trading OS" (Flask/Celery) with many crypto and broker adapters | **3** | **Reference** | A live-vs-backtest deviation report: per-fill slippage against the signal bar's close, plus latency |
| **investing-algorithm-framework** | Python framework for vector and event backtests with stateless cloud deployment | **3** | **Reference** | Cross-study robustness ranking: the "held-up ratio" of OOS to in-sample metrics, worst case across regimes |
| **QuantHedgeFund** | DuckDB, MLflow, Prefect and ib_insync "Quant Science" style stack | **2.5** | **Reference (one idea)** | A strategy governance record with stage (SHADOW/PAPER/LIVE) and a TTL that halts trading when approval expires |
| **rust-finance** | Rust TUI "terminal" crate zoo (exchange protocols, risk, backtest) | **2** | **Reference only** | Write-ahead log of order mutations with LSN replay, and an "engine consistency check" running one strategy under two configs |
| **FinWorld** | Academic platform for ML/DL/RL/LLM finance tasks (gym-style envs) | **2** | **Skip** | Registry-driven configs (mmengine) for many model families; the trading environment is too naive to reuse |
| **eiten** | Toy portfolio toolkit (eigen, MVP, max-Sharpe, GA portfolios) with yfinance | **1.5** | **Skip** | None worth adopting. Its "backtest" is in-sample |
| **openquant** | CLI "AI hedge fund" proof of concept (agents, Alpaca/Kalshi/paper brokers, MCP) | **1.5** | **Skip** | A minimal `BaseBroker` Protocol with a mode attribute; the backtest has severe look-ahead |
| **Hedge_Fund_Algo** | Two Alpaca scripts (long/short bots), GA keyword optimiser, tiered "ratchet" stops | **1** | **Skip** | None. A cautionary example of in-sample GA tuning and non-idempotent order ids |

---

## 2. Per-repo analysis

### 2.1 live (ml4t-live): primary reference for L6/L7

**Purpose.** This is the live-deployment library of the ML4T ecosystem. The same `Strategy` callbacks run under `ml4t.backtest` and live. There are adapters for IB (ib_async) and Alpaca, feeds (OKX stable; others marked experimental), and a `SafeBroker` that wraps any broker with risk checks, shadow mode and persistence. It is about 13.5k lines of source, heavily tested, with an explicit claims register (`docs/claim-evidence.md`).

**Architecture.**
- `src/ml4t/live/protocols.py` defines `BrokerProtocol` (sync, strategy-facing), `AsyncBrokerProtocol` (adapter-facing) and `DataFeedProtocol`. The async protocol carries `connect/disconnect`, `is_connected_async`, `execution_capabilities -> frozenset[ExecutionCapability]`, `assert_paper_trading()`, `assert_live_trading()`, `get_positions_async`, `get_pending_orders_async(asset=None)`, `get_account_value_async`, `get_cash_async`, `submit_order_async`, `cancel_order_async`, `replace_order_async` and `close_position_async`. The strategy-facing protocol also has *target intents*: `register_target_intent`, `get_child_order_intents`, `get_intent_reconciliations` and `export_target_intent_state`. These are canonical target → child order → reconciliation objects defined in the separate `ml4t.specs` package, which is not in this clone.
- `src/ml4t/live/safety.py` (2,660 lines) holds `ExecutionMode {SHADOW, PAPER, LIVE}`, `LiveRiskConfig` (16 limits), `RiskState` (persisted), `VirtualPortfolio` (the shadow book) and `SafeBroker`.
- `src/ml4t/live/persistence.py` has `SecureStateStore` and `SecureAuditJournal`.
- `src/ml4t/live/engine.py` is an asyncio event loop for I/O plus one worker thread for strategy callbacks. It has a watchdog, SIGINT/SIGTERM handling and a feed-continuity tracker (`feeds/events.py`: ACCEPT/DUPLICATE/gap).
- `src/ml4t/live/orders.py` has `CanonicalOrderRequest`. It validates a request once and uses the same object for checks and submission. `validate_result(order)` raises `BrokerOrderContractError` if the adapter returns something other than what was requested. `UnsupportedOrderCapabilityError` fires when e.g. a STOP_LIMIT goes to a venue that has not declared support.

**Best ideas (evidence).**
1. **Ordered submit path** (`safety.py` `_submit_order_unlocked`, ~L1354-1512). Steps: canonicalise → snapshot `state_before` → risk checks (kill switch, allowed/blocked asset, data staleness, daily loss, duplicate within a dedup window, rate limit, order value/shares, position limits *including pending-order reservations*, limit-price deviation, drawdown, kill switch again) → `record_event("order_submission_intent")` → broker call → `validate_result` → on reject, restore `state_before` and journal `order_rejected` → on accept, `_commit_accepted_order` and journal `order_submitted`. If the post-accept persistence fails it raises `AcceptedOrderPersistenceError(... "do not retry")`. This rule (an accepted order whose record failed must never be blindly retried) is exactly what our runner lacks.
2. **Pending-order risk reservations** (`_pending_risk_reservations`, ~L1881). Every working order's remaining quantity is valued at the *max* of its limit, stop, last snapshot and position prices, and counted against position and exposure limits. This is a conservative, fail-closed estimate (it raises `BrokerSnapshotError` if no price is available).
3. **Secure persistence** (`persistence.py`):
   - `_atomic_write` writes to a temp file, fsyncs it, renames it over the target, then fsyncs the directory.
   - Files are created with mode 0o600.
   - Symlinked or unsafe paths are rejected.
   - Duplicate JSON keys are rejected.
   - `SecureStateStore.save(payload, expected_generation=...)` is a compare-and-swap on a monotonically increasing generation, stored with a checksum.
   - `acquire_writer()` takes an exclusive `flock`. A second writer gets `ConcurrentStateWriterError`.
   - `SecureAuditJournal.append` hash-chains entries (each records the previous hash and a sequence number). A separate head file holds a checksum, and `validate()` re-scans the chain.
   - A `fault_injector` hook lets tests crash at each write stage.
4. **Startup reconciliation as a gate** (`connect()`, ~L2565). The adapter subscribes to order and position events *before* taking the initial snapshot (`brokers/ib.py` L~205, comment "Subscribe before sync so updates cannot be missed"). SafeBroker then builds a reconciliation report (persisted vs broker positions and pending orders, plus unresolved "replacement gaps") and refuses to connect when `fail_on_reconciliation_mismatch` is set.
5. **Execution identity assertions** (`brokers/ib.py` `assert_paper_trading` / `assert_live_trading`). Paper requires ports 4002/7497 and an account matching `DU\d+`. Live requires ports 4001/7496, an explicitly configured account equal to the connected one, and a non-DU account. Alpaca checks the SDK's paper endpoint. SafeBroker calls these against the configured `ExecutionMode` before any order. This cheaply prevents the worst operational mistake: running paper config against a live account, or the reverse.
6. **Replacement gaps.** For cancel/replace, SafeBroker records `order_replacement_gap_opened` *before* the cancel so a crash between cancel and new submit can be detected on restart, and resolves the gap during reconciliation.
7. **Snapshot invalidation** (`ib.py` `_invalidate_snapshot`). Any adapter error marks the cached positions/orders as unusable. Reads then raise instead of returning stale data.
8. **Qualification as a first-class artifact** (`docs/qualification.md`). A credential-free gate runs (lint, typing, deterministic integration, controlled faults, a performance soak). A *separate* protected paper workflow then runs a scripted lifecycle on real paper accounts: verify the paper identity, read positions/cash, check that an unsupported capability and a risk-policy breach are rejected, place a tagged one-share limit order, observe the ACK, reconnect and reconcile, replace, cancel, clean up, and reconcile from a fresh process. A six-hour soak follows.

**Red flags.**
- Shadow mode fills instantly at the current snapshot price with no commission or slippage (`VirtualPortfolio.process_fill`; shadow branch in `_submit_order_unlocked`), so a shadow P&L is optimistic.
- The async plus worker-thread architecture is necessary for streaming bars and is overkill for a once-a-day decision.
- The core contracts (`ml4t.specs`, `ml4t.backtest`) live in sibling packages that were not cloned, so the target-intent semantics (`ResidualPolicy`, `RoundingPolicy`, `TargetMeasure`) appear only as imports in `tests/contracts/test_causal_strategy_parity.py`.
- `dedup_window_seconds=1.0` blocks repeats only within one second. That is useful for loops but no substitute for deterministic client ids.

**Verdict.** This is the template for our L6/L7 hardening. Copy its *semantics*: intent journal, atomic CAS state, writer lock, identity assertions, reservations and reconciliation gate. Do not copy its runtime.

### 2.2 qlib: data layer, experiments, exchange semantics

**Purpose.** An end-to-end AI-quant research platform: data, models, backtest, online serving and RL execution.

**Data layer.**
- **Storage.** `qlib/data/storage/file_storage.py` keeps one float32 `.bin` per `(instrument, field, freq)` (`<inst>/<field>.<freq>.bin`). The first element is a start index into a shared calendar file, so dates are not stored per series. Reads are memory-cheap slices.
- **Providers.** `qlib/data/data.py` splits provider ABCs: `CalendarProvider`, `InstrumentProvider` (index membership with date ranges, i.e. survivorship-aware universes), `FeatureProvider`, `PITProvider`, `ExpressionProvider` and `DatasetProvider`. There are Local and Client (socket server) variants behind one `BaseProvider`.
- **Expression engine** (`qlib/data/ops.py`, ~1.7k lines). Features are strings such as `Mean($close,5)/Ref($close,1)` parsed into an operator tree (Elem, Pair, Rolling, Ref, If, Quantile, Slope, Rsquare, and others). Every node implements `get_longest_back_rolling()` and `get_extended_window_size() -> (left, right)`. `left` is the warm-up needed; `right > 0` means the expression references the future (`Ref(x, -k)`). The loader extends the query window by `left` to avoid NaN warm-up and trims afterwards.
- **PIT** (`qlib/data/pit.py`). Fundamentals are stored as `<observe_time, period_time, value>`. Operator `P(...)` collapses period-indexed data to one value per observation date. It raises explicitly when the period expression needs a future period ("PIT database does not support referring to future period").
- **Cache** (`qlib/data/cache.py`). There are `MemCache`, `DiskExpressionCache` and `DiskDatasetCache`, keyed by `hash_args(instrument, field, freq)` / query hash. Expression results are cached by content.
- **Handlers** (`qlib/data/dataset/handler.py`). `DataHandlerLP` keeps raw, `infer` and `learn` views. Shared processors apply to both, infer processors to inference, learn processors only to training data (e.g. dropping NaN labels or CSRankNorm of labels). `fit_start_time`/`fit_end_time` bound processor fitting. This is a well-engineered version of the split-aware preprocessing we already require.

**Experiment management** (`qlib/workflow/recorder.py`, `record_temp.py`, `online/`).
- `MLflowRecorder.start_run` logs params, metrics, artifacts and tags. `_log_uncommitted_code` stores `git diff` and `git diff --cached` as artifacts, because a commit hash alone does not reproduce a dirty tree.
- `RecordTemp` subclasses (`SignalRecord` → `SigAnaRecord` (IC/ICIR) → `PortAnaRecord`) declare `artifact_path` and `depend_cls`. A downstream analysis checks that its upstream artifact exists in the same recorder. This forms a small artifact DAG per run.
- `load_object(..., trusted=False)` restricts unpickling of artifacts. That is a recent security hardening worth noting.
- `OnlineManager` (`online/manager.py`) runs `routine(cur_time)`: retrain via `RollingStrategy.prepare_tasks`, switch online models, prepare signals. Crucially, `simulate(end_time)` replays the *online* routine day by day over history, so the production pipeline can be checked against the offline backtest.

**Exchange simulation** (`qlib/backtest/exchange.py`). Constructor knobs:
- `deal_price` (buy and sell may differ, e.g. `$vwap`).
- `limit_threshold` (price-limit expressions, i.e. not tradable at limit-up/down).
- `volume_threshold` (`("cum", "0.2*DayCumsum($volume,...)")` or `("current", "$bidV1")`: a participation cap, with cumulative caps decremented by amounts already dealt).
- `open_cost`/`close_cost` (asymmetric, for stamp duty).
- `min_cost` (ticket minimum).
- `impact_cost`.

`_calc_trade_info_by_order` clips by volume *first* (simulating rejection of oversize orders), then by cash, then rounds to the trade unit using `$factor`, so lot sizes apply to raw shares even when prices are adjusted. `NestedExecutor` plus `TradeDecision`/`TradeRange` let a daily portfolio decision be executed by an inner intraday executor (TWAP/VWAP or RL), with order-level indicators collected per level.

**Red flags.**
- Impact is `impact_cost * (trade_val / total_trade_val)^2` added to the cost *rate*, so dollar cost is cubic in participation. That contradicts the square-root law we use. Do not copy it.
- Shorting is unsupported in the exchange ("TODO: make the trading shortable").
- `TopkDropoutStrategy` defaults (`only_tradable=False`, `forbid_all_trade_at_limit=True`) carry an in-code note that the defaults should flip "as it is consistent with reality". Published benchmark numbers on these defaults are therefore not fully realistic.
- Heavy China-A-share bias (limit up/down, 100-share lots).
- MLflow plus pickle artifacts is a large dependency and a security surface.
- The `.bin` format has no `available_at`; PIT exists only for fundamentals.

**Verdict.** Adopt the static window/causality metadata, the participation-cap semantics, record dependencies and `git diff` capture, and the online-simulate parity idea. Keep our Parquet/DuckDB store.

### 2.3 StockSharp: adapter pipeline and risk rules

**Purpose.** A long-lived C# platform: connectors (FIX, crypto, brokers), strategy designer, backtest emulator, matching engine. 3k files.

**Architecture.** Everything is a `Message` (`Messages/*.cs`: `OrderRegisterMessage`, `ExecutionMessage`, `PositionChangeMessage`, `ConnectMessage`, and so on) flowing through `IMessageAdapter`s. Cross-cutting behaviour comes from wrapping adapters (`MessageAdapterWrapper`):
- `Algo/HeartbeatMessageAdapter.cs`: reconnect with `ReConnectionSettings` (attempt counts, intervals, separate timeouts for initial connect vs reconnect).
- `Algo/OfflineMessageAdapter.cs`: queues outbound messages while disconnected.
- `Algo/Risk/RiskMessageAdapter.cs`, `Algo/Commissions/CommissionMessageAdapter.cs`.
- `Algo/TransactionOrderingMessageAdapter.cs`: orders execution reports that arrive out of order.
- `Algo/FillGapsMessageAdapter.cs`, `Algo/LatencyManager`, and others.

`BasketMessageAdapter` routes across multiple venues.

**Best ideas.**
1. **Risk rules with actions** (`Algo/Risk/IRiskRule.cs`, `RiskActions.cs`, `RiskMessageAdapter.cs`). A rule is `ProcessMessage(Message) -> bool` with an `Action ∈ {ClosePositions, StopTrading, CancelOrders}`. The rules see *both* outbound orders and inbound fills/PnL. Examples: `RiskPnLRule`, `RiskPositionSizeRule`, `RiskPositionTimeRule`, `RiskOrderFreqRule`, `RiskSlippageRule`, `RiskCommissionRule`, `RiskErrorRule`. When a rule fires, the adapter emits `OrderGroupCancelMessage(ClosePositions)`, sets `_isTradingBlocked`, or cancels all orders. This maps one-to-one onto our `KillLevel` (CANCEL_ORDERS, FLATTEN, PAUSE).
2. **PositionTargetManager** (`Algo/PositionManagement/PositionTargetManager.cs`). This is a per-(security, portfolio) *target position* controller: `SetTarget`, `CancelTarget`, `IsTargetReached` within `PositionTolerance`, `MaxRetries`, and cancel-and-restart of the active algo when the target changes. It is the execution-side twin of our target-weights contract.
3. **Emulator settings** (`Algo.Testing/MarketEmulatorSettings.cs`): `MatchOnTouch`, `Failing` (probability that an order is rejected), `Latency`, `CheckMoney`, `CheckShortable`, `CheckTradableDates`, pluggable `CommissionRules`. Failure and latency injection inside the paper venue is the cheap way to exercise reject and partial paths.

**Red flags.** C#, so nothing is portable as code. The connector breadth comes with commercial components. The message-bus generality is far beyond what a daily cross-sectional book needs.

**Verdict.** Take the *decorator chain* idea (risk and journaling as wrappers around a venue adapter), rule → action mapping, target-position controller semantics, and failure injection in the paper broker.

### 2.4 Hedgefund (HKUDS Vibe-Trading): mandate gate and audit ledger

**Purpose.** An LLM agent platform (FastAPI, React, Electron, MCP) with a large multi-market backtester (`agent/backtest/engines/*`: China-A, futures, crypto, forex, global equity, India, Korea, options) and a guarded live layer (`agent/src/live/*`).

**Best ideas.**
1. **Mandate-gated live orders** (`agent/src/live/order_guard.py` docstring, `live/mandate/model.py`, `live/enforcement.py`). The gate runs fail-closed before any broker write:
   - load the mandate (unknown schema version → DENY);
   - check consent expiry (`consent.expires_at` passed → DENY and re-authorise);
   - check the halt flag (no remote call at all);
   - extract the order intent (unparseable → DENY);
   - read positions and balance;
   - `check_mandate`, which returns ALLOW, DENY (structural: universe or instrument) or PAUSE_FOR_REAUTH (quantitative caps).

   `HardCaps` carries `max_order_notional_usd`, `max_total_exposure_usd`, `max_leverage` and `max_trades_per_day`. `UniverseConstraint` sets minimum market cap and ADV. For quantity-sized orders, the gate prices the order from a live quote and enforces the *larger* of the explicit notional and qty × price. With no quote, it denies. Orders are `repeatable = False`, so a live order is never silently re-issued. The daily trade counter increments only on a confirmed non-error forward.
2. **Compliance ledger** (`agent/src/live/audit.py`). Every live action (placed, gate-rejected, mandate committed, breach, halt tripped/cleared) appends one redacted record. Records are fsynced and tamper-evident via a chain ledger. The ledger is separate from research traces so it survives cleanup, and each record links to the mandate snapshot and consent record. Their changelog admits that the test suite once wrote fabricated `order_rejected` records into the real ledger. The lesson for us: the state root must be injectable and tests must never touch the default path.
3. **Per-market rule hooks** (`agent/backtest/engines/base.py`). Subclasses implement `can_execute(symbol, direction, bar)`, `round_size`, `calc_commission(size, price, direction, is_open)`, `apply_slippage`, `execution_open(bar)`/`valuation_open(bar)`. Signals are shifted one bar "on each symbol's OWN calendar" (L211-229) and forward-filled with a limit (5-10 bars) so long halts are not masked.
4. Their changelog note "Backtest reports show the book that actually filled" makes a point we should test for: reports must use realised weights, not optimiser targets. (Our `BacktestResult.weights` is already end-of-day realised, which is good.)

**Red flags.** The project is huge and agent-centric, and much of it is LLM tooling outside our v1. The live gate wraps MCP broker tools, which is a pattern we explicitly reject (ADR-9).

**Verdict.** Adopt the mandate-with-expiry concept, the "larger of notional and qty × quote" pricing rule, and the ledger discipline.

### 2.5 QuantDinger

An "AI trading OS" (Flask, Celery, Postgres) with many crypto venues plus Alpaca/IBKR (`backend_api_python/app/services/live_trading/*`).

**Best ideas.**
- `services/dry_run_deviation.py`: for each live trade, find the bar containing the fill and the *previous closed bar* (what a vanilla backtest would use). Report signed slippage in bps, latency in ms, mean/median/p90, total cost in $, and a qualitative verdict. All of it is derived on demand without new schema.
- `live_trading/fill_recovery.py`: when `wait_for_fill` returns zero but the venue actually filled, infer the fill from the position delta versus `pre_position_qty`.
- `capabilities.py` keeps a `VenueCapability` registry (spot/swap).

**Red flags.** Crypto- and LLM-codegen-centric, with commercial hooks (billing, community, partner attribution). Strategy code is AI-generated and executed. The engineering is broad rather than deep.

**Verdict.** Reference: use the deviation report and position-delta fill recovery.

### 2.6 investing-algorithm-framework

A Python framework with vector and event backtests, an SQLAlchemy order/position store, CCXT executors, and deploy-to-Lambda/Azure-Functions CLI.

**Best ideas.**
- `analysis/robustness.py` `rank_by_cross_study_robustness`: per metric, OOS/IS "held-up ratio", oriented so that higher always means better. For penalty metrics like drawdown the ratio is inverted. Aggregation across OOS studies is mean or worst-case min.
- `domain/blotter.py`: slippage models (`VolumeShareSlippage(volume_limit=0.025, price_impact=0.1)` with `max_fill_amount`, `VolumeImpactSlippage(impact_power=0.5)`) that serialise to and from dicts for reproducible bundles.
- `app/stateless/`: an invocation-per-run design where state lives entirely in the store. This is effectively our daily runner model.
- Pluggable `OrderExecutor`/`PortfolioProvider` with `priority` and `supports_market`.

**Red flags.** The backtest limit-order fill (`services/order_service/order_backtest_service.py` `has_executed`) fills the *full* amount when low ≤ limit (buy) or high ≥ limit (sell). There is no queue position, no volume cap and no adverse selection. Crypto-first.

**Verdict.** Reference: the robustness ratio and serialisable slippage models.

### 2.7 QuantHedgeFund

DuckDB, MLflow, Prefect/Luigi, Streamlit, ib_insync.
- `qsresearch/governance/manager.py` stores approved strategies with `strategy_hash`, `config_json`, `regime_snapshot`, `human_rationale`, `approved_by`, `stage`, `ttl_expiry` and `mlflow_run_id`.
- `omega/trading_app.py::_validate_risk` refuses orders when no approved strategy exists, when its TTL has expired (it also halts), when the stage is SHADOW (signal recorded, execution suppressed), or when the stage is PAPER on a live account.

That stage plus TTL governance is the one idea worth taking.

Red flags:
- `order_target_percent` waits up to 2 s for a snapshot price, then sends market/adaptive orders with no deterministic order id.
- Risk checks run per order rather than per basket.
- There is an LLM strategy generator.

### 2.8 rust-finance

A 100k-line Rust workspace. Much of it is a vendored `curve25519-dalek-patch`, plus NASDAQ ITCH/OUCH, NYSE Pillar/XDP and Polymarket crates. The README markets "institutional-grade", "nanosecond-precision timestamps and sub-millisecond latency", which a TUI with REST/WebSocket retail feeds cannot meaningfully claim.

Useful ideas:
- `crates/risk/src/wal.rs`: a WAL of `OrderSubmitted/OrderFilled/OrderCancelled...` entries with LSN, logged before apply, with periodic checkpoints and replay after restart (credited to NautilusTrader's pattern).
- `crates/backtest/src/robustness.rs`: `cost_sensitivity_matrix`, `capacity_degradation`, `engine_consistency_check` (one strategy under two configs; correlation and Sharpe delta), and `generate_reproducibility_proof`.

Red flag: the function named `probability_of_backtest_overfitting` is *not* CSCV PBO. It uses fixed alternating IS/OOS halves, there is no strategy selection across a combinatorial split set, and the strategy object carries state from IS into OOS. Reporting a "PBO" from it would mislead.

### 2.9 FinWorld

An academic platform (arXiv 2508.02292) unifying forecasting, RL trading, portfolio and LLM tasks via mmengine registries. `finworld/environment/environment_general_trading.py::step` executes buy/sell at the *same* bar's close the state was built from. Costs are a flat `transaction_cost_pct`, and the reward is the discounted one-step return. That makes the environment unsuitable as a trading simulator. The README warns that it is a preview with missing components. Skip.

### 2.10 eiten

Eigen, min-variance, max-Sharpe and GA portfolios on yfinance. `backtester.py::back_test` evaluates weights on the *same* history they were fitted on, and `simulator.py` Monte-Carlos future prices from historical returns. That is in-sample by construction. Skip.

### 2.11 openquant

A CLI with "agents" and Alpaca/Kalshi/paper brokers. `strategies/base.py::backtest` loops over historical bars, but at each step it calls `self.generate_signal(ticker, data)` with the *live* data resolver, i.e. today's information. Stop and target levels derived from today are then applied to past entry prices. It applies no costs and swallows exceptions. This is severe look-ahead. Only the small `BaseBroker` Protocol (`brokers/base.py`, with a `mode`) is unobjectionable. Skip.

### 2.12 Hedge_Fund_Algo

Alpaca paper bots. The README claims a "proprietary Ratchet" and that the system will "consistently harvest alpha", with no out-of-sample evidence.
- `Sentiment_Optimizer.py` evolves keyword lists by GA on 10 years of headlines with no hold-out.
- `optimizer_long.py` grid-searches z-score thresholds in-sample.
- Order ids are `f"algo_{label}_{symbol}_{int(time.time())}"` (`Hedge_Fund_Bot.py` L205), which defeats idempotency.

Skip.

---

## 3. Proposals for our system (ranked)

Ranking is by expected reduction in the probability-weighted loss from operational failure, then by fidelity of the research signal. In a daily strategy with modest edge, one duplicated basket, a missed reconciliation break, or a backtest that over-fills illiquid names can wipe out a year of alpha. These fixes are cheap compared with any new signal.

### P1. Durable intent journal and atomic, single-writer state (WAL semantics)
- **Rationale.** The runner's invariant should be: *no broker side effect without a durable prior record, and no record that claims a side effect which did not happen.* A crash between any two steps must be recoverable by reading the journal and querying the broker. Today we submit, then log, and we write state non-atomically. Write-ahead logging is the textbook solution: durability first, then the effect, then the confirmation.
- **Sources.** live `persistence.py` (`_atomic_write`, `SecureStateStore` generation CAS, `acquire_writer` flock, `SecureAuditJournal` hash chain), live `safety.py` submit path ("do not retry"), rust-finance `risk/src/wal.rs`, Vibe `live/audit.py`.
- **Where.** New `quantfund/core/persist.py`; refactor `live/runner.py::StateStore`, `risk/killswitch.py`, `execution/broker.py::PaperBroker`. Amend SPEC-06 §06.7/06.8 (new §06.10 "Persistence").
- **Interface.**
  ```python
  class AtomicJSON:                       # temp → fsync → rename → fsync(dir); mode 0o600
      def load(self) -> tuple[dict, int] | None          # (payload, generation); CorruptStateError on checksum fail
      def save(self, payload: dict, expected_generation: int | None) -> int
  class WriterLock:                       # fcntl.flock(LOCK_EX|LOCK_NB) on <state>/.lock
      def __enter__(self) -> "WriterLock"; def __exit__(...)
  class Journal:                          # append-only JSONL, each line {seq, ts, prev_hash, hash, event, payload}
      def append(self, event: str, **payload) -> dict    # fsync per append
      def validate(self) -> tuple[int, str]              # raises on broken chain
      def since(self, seq: int) -> Iterator[dict]
  # runner order of events per date:
  # run_started → preflight_completed → decision_computed(targets, orders) →
  #   for each order: order_intent(coid) → [broker.submit] → order_submitted(coid, broker_id) | order_rejected
  # → run_completed(nav_after)
  ```
  Recovery rule: if the journal shows `order_intent` without `order_submitted`/`order_rejected` for a coid, call `broker.get_order(coid)` before anything else. If found, journal `order_submitted(recovered=True)`. If absent, journal `order_abandoned`, and only then may that date's run resume. The idempotency gate keys on `run_completed`, not on any decision line.
- **Acceptance criteria.** (a) A fault-injected crash after each of the N write stages, then a restart, produces no duplicate submission and a consistent state (property test over all crash points). (b) A second concurrent runner exits with `ConcurrentWriter`. (c) Truncating or modifying any journal line makes `validate()` fail and preflight fail. (d) A corrupt state file fails preflight closed and is never silently reset.
- **Effort.** M. **Dependencies.** None (stdlib `fcntl`, `os.fsync`). P2 adds `get_order`.
- **Risks.** fsync latency is irrelevant at daily frequency. `flock` semantics differ on network filesystems, so state must be on local disk (state it in the runbook). Journal growth needs monthly rotation that carries the head hash forward.

### P2. Broker protocol v2 (capabilities, identity, order lookup, snapshots)
- **Rationale.** Our protocol can't express the questions recovery and reconciliation need: is this the right account, did order X reach the venue, what filled since T, is my snapshot fresh? Without them every adapter would invent its own semantics, and adapter differences become silent P&L differences.
- **Sources.** live `protocols.py` (`AsyncBrokerProtocol`), `orders.py` (`CanonicalOrderRequest.validate_result`, capability errors), `brokers/ib.py` (identity assertions, subscribe-before-snapshot, `_invalidate_snapshot`), `brokers/alpaca.py` (`client_order_id` ≤48 alnum/-/_); StockSharp `IMessageAdapter`; QuantDinger `capabilities.py`.
- **Where.** `quantfund/execution/broker.py` (SPEC-06 §06.6 rewrite). It stays synchronous: we are daily, and an adapter may run its own event loop internally.
- **Interface.**
  ```python
  class Mode(StrEnum): SHADOW="shadow"; PAPER="paper"; LIVE="live"
  class Capability(StrEnum): MARKET="market"; LIMIT="limit"; MOO="moo"; MOC="moc"; LOO="loo"; SHORT="short"; FRACTIONAL="fractional"
  @dataclass(frozen=True) class AccountSnapshot: account_id: str; mode: Mode; cash: float; nav: float; buying_power: float; as_of: datetime
  @dataclass(frozen=True) class BrokerOrder: client_order_id: str; broker_order_id: str | None; symbol: str; signed_qty: int
      order_type: str; limit_price: float | None; tif: str; state: OrderState; filled_qty: int; avg_price: float | None; updated: datetime
  class Broker(Protocol):
      mode: Mode
      def connect(self) -> None; def disconnect(self) -> None; def is_connected(self) -> bool
      def capabilities(self) -> frozenset[Capability]
      def assert_mode(self, expected: Mode, account_id: str | None) -> None   # raises IdentityMismatch
      def account(self) -> AccountSnapshot
      def positions(self) -> dict[str, int]                                   # raises StaleSnapshot after any adapter error
      def open_orders(self) -> list[BrokerOrder]
      def get_order(self, client_order_id: str) -> BrokerOrder | None         # lookup by OUR id
      def submit(self, order: Order) -> BrokerOrder                           # must echo coid; contract-checked
      def cancel(self, client_order_id: str) -> bool
      def fills(self, since: datetime) -> list[Fill]
  ```
  `submit` results are validated (`symbol`, `signed_qty`, `order_type`, `coid` must equal the request), otherwise `BrokerContractError` trips the kill switch to CANCEL_ORDERS. Our 20-hex coid fits Alpaca's 48-char rule and IB's `orderRef`.
- **Acceptance criteria.** A contract test suite (`tests/contracts/test_broker_contract.py`) parametrised over every adapter (PaperBroker now, later IB/Alpaca fakes): idempotent resubmit returns the same order; `get_order` finds a submitted coid after a reconnect; `assert_mode(LIVE)` fails on the paper broker; `positions()` raises after a simulated disconnect until reconnect plus resnapshot; an order type outside `capabilities()` is rejected before any side effect.
- **Effort.** M (protocol and paper broker); L per real adapter. **Dependencies.** P1.
- **Risks.** Over-abstracting for venues we don't use. Keep the capability set minimal and grow it only from tests.

### P3. Expected-position reconciliation (fill-aware), replacing the naive diff
- **Rationale.** Reconciliation should compare what we *believe* (last snapshot + journaled fills + still-working orders) with what the broker reports. The current diff of persisted positions against broker positions breaks deterministically on the first real overnight fill (gap 3). A false break costs a missed trading day, while a missed true break means trading on a wrong book. Both are avoidable.
- **Sources.** live `safety.py` `_build_reconciliation_report`, `preview_reconciliation_async`, startup block; QuantDinger `fill_recovery.py` (position-delta inference); StockSharp `TransactionOrderingMessageAdapter`.
- **Where.** `quantfund/execution/journal.py::reconcile` → new `execution/reconcile.py`; used in `live/runner.py::preflight`. SPEC-06 §06.7.
- **Interface.**
  ```python
  @dataclass class ReconReport:
      clean: bool; position_breaks: list[tuple[str, int, int]]   # (symbol, expected, broker)
      unknown_orders: list[BrokerOrder]; missing_orders: list[str]; unexplained_fills: list[Fill]
  def expected_positions(snapshot: dict[str,int], fills: Iterable[Fill]) -> dict[str,int]
  def reconcile_book(snapshot, journal_fills, broker_positions, broker_open_orders, journal_open_coids, tol=0) -> ReconReport
  ```
  Each evening the runner (a) pulls `fills(since=last_run_completed)`, (b) classifies them against journaled coids (matched / override / unexplained), (c) checks that `expected_positions(snapshot, fills) == broker.positions()`, and (d) checks that broker open orders equal the journal's open coids. Any break means a halt, with the report journaled.
- **Acceptance criteria.** (a) The overnight-fill scenario (submit at t, fill at t+1 open, run at t+1 close) is clean. (b) A manual trade at the broker shows up as `unexplained_fills` plus a position break, and halts. (c) A partial fill with a residual working order is clean and the residual is reported. (d) A test proves the current naive check would have halted in scenario (a), as a regression guard.
- **Effort.** S-M. **Dependencies.** P1, P2 (`fills(since)`, `open_orders`).
- **Risks.** Corporate actions (splits) change share counts without fills. The reconciler needs a corporate-action adjustment input, or it raises false breaks on split days; flag such breaks as `ca_suspected`.

### P4. Execution modes and a promotion state machine with TTL (shadow → paper → live)
- **Rationale.** Before risking capital, we want a forward, out-of-sample record produced by *the exact production code path*. A shadow book that trades virtually on real data is the cheapest such evidence, and the only kind immune to backtest-construction bias. A stage plus expiry governance record makes graduation explicit and forces periodic re-approval, which also bounds how long a decaying strategy can trade unattended.
- **Sources.** live `ExecutionMode` and `VirtualPortfolio`; QuantHedgeFund `governance/manager.py` (`stage`, `ttl_expiry`) and `trading_app._validate_risk`; Vibe mandate `consent.expires_at` and PAUSE_FOR_REAUTH.
- **Where.** `quantfund/live/runner.py`, new `live/governance.py`, and `ShadowBroker` in `execution/broker.py`. New SPEC-06 §06.11; link it to the research ledger's `promote` decision (SPEC-03).
- **Interface.**
  ```python
  @dataclass(frozen=True) class Approval:
      strategy: str; version: str; config_hash: str; ledger_trial_id: str
      stage: Mode; approved_by: str; approved_at: datetime; expires_at: datetime
      caps: RiskLimits          # stage-specific (e.g. LIVE gross capped at 25% for first 60 sessions)
  class ShadowBroker(Broker): # fills at NEXT session's open from Panel, using CostModel + participation cap (P6)
      mode = Mode.SHADOW
  ```
  Preflight adds `approval_valid`: the current `config_hash` matches, `now < expires_at`, and `broker.mode == approval.stage` (via `assert_mode`). Promotion requires ≥ N shadow sessions with realization ratio ≥ x (from `monitoring`) and no technical incident.
- **Acceptance criteria.** (a) An expired approval means preflight FAIL and no orders. (b) A config hash change without re-approval means FAIL. (c) Shadow equity over a replayed period matches `run_backtest` within tolerance (shares P7's harness). (d) A PAPER approval against a broker reporting LIVE means FAIL.
- **Effort.** M. **Dependencies.** P1, P2, P6.
- **Risks.** TTL fatigue: operators rubber-stamp renewals. Require the renewal to attach the latest monitoring report hash. Shadow fills that are too optimistic (the ml4t flaw) would inflate promotion evidence, so shadow *must* use the same next-open fill and cost model as the backtest.

### P5. Pending-order reservations and a rule → action risk layer
- **Rationale.** Limits are properties of the book that *could* exist once working orders fill. Ignoring working orders allows a breach by construction (e.g. a residual from yesterday plus today's basket). Separately, some risks are only visible after the fact (daily loss, realised slippage, rejection streaks), so they need rules on inbound events, not just pre-trade checks.
- **Sources.** live `_pending_risk_reservations` (max-price valuation), `_check_rate_limit`, `_check_daily_loss`, `_check_price_deviation`, `_check_data_staleness`; StockSharp `IRiskRule.ProcessMessage` + `RiskActions`; Vibe "larger of notional and qty × quote".
- **Where.** `quantfund/execution/pretrade.py` (add `open_orders` argument); new `risk/rules.py` evaluated in the runner after fills ingestion and before decisions. SPEC-06 §06.5 and SPEC-05 §05.8.
- **Interface.**
  ```python
  def check_orders(orders, positions, prices, nav, limits, kill_level, open_orders: list[BrokerOrder] = (), ...) -> list[CheckResult]
  # reservation: each open order's remaining qty valued at max(limit_price, last_close, ref_price)
  class RiskRule(Protocol):
      name: str; action: KillLevel          # PAUSE_SIGNALS | CANCEL_ORDERS | FLATTEN
      def evaluate(self, ctx: RiskContext) -> RuleBreach | None
  # built-ins: DailyLossRule, DrawdownLadderRule, RejectStreakRule(k), SlippageRule(bps over expected, n fills),
  #            ContractViolationRule, StaleDataRule
  ```
  A breach trips the latched `KillSwitch` at `rule.action` and journals the event.
- **Acceptance criteria.** (a) An existing working buy of 4% plus a new 2% buy against a 5% name cap rejects the new order. (b) Three consecutive broker rejects trip CANCEL_ORDERS. (c) Realised slippage 3σ above model over 10 fills trips PAUSE_SIGNALS. (d) Existing AC-06.5.x still pass.
- **Effort.** S-M. **Dependencies.** P2 (`open_orders`), P8 (slippage rule input).
- **Risks.** Over-triggering halts. Every rule gets a documented false-positive budget and a dry evaluation mode first.

### P6. Participation cap with residual carry in the backtester and paper/shadow brokers
- **Rationale.** The square-root law prices impact, but beyond ~10-20% of ADV the fill itself is not available at the open auction. Filling 100% of every order overstates capacity and Sharpe for small names, which is exactly the region where cross-sectional alphas concentrate. Clipping the fill and carrying (or dropping) the residual makes the backtest's implementability honest, and it makes turnover-heavy signals pay their real cost in tracking error.
- **Sources.** qlib `Exchange(volume_threshold=...)`, `_clip_amount_by_volume` (clip first, then cash, then lot rounding), `min_cost`; investing-algorithm-framework `VolumeShareSlippage.max_fill_amount`; StockSharp emulator `CheckMoney/CheckShortable`.
- **Where.** `quantfund/backtest/engine.py` (`BacktestConfig.max_participation`, `residual_policy`, `min_commission`), shared helper in `costs/models.py`; `PaperBroker`/`ShadowBroker`. SPEC-06 §06.1 gets a new rule 10.
- **Interface.**
  ```python
  @dataclass(frozen=True) class BacktestConfig: ...; max_participation: float | None = 0.10   # of trailing ADV shares (≤ t)
      residual_policy: Literal["carry", "drop"] = "carry"; min_commission: float = 0.0
  def clip_to_participation(delta_shares: np.ndarray, adv_shares: np.ndarray, cap: float) -> tuple[np.ndarray, np.ndarray]  # (filled, residual)
  # BacktestResult gains: unfilled (DataFrame date×symbol residual shares), participation (filled/ADV)
  ```
  `carry` re-submits the residual the next day (a residual target is kept until a new target row arrives). `drop` discards it and logs it to `missed`.
- **Acceptance criteria.** (a) An order of 3× ADV with cap 0.1 fills over ≥30 sessions under carry, and on day 1 only under drop with `missed` recorded. (b) `max_participation=None` reproduces current results bit for bit. (c) Capacity curve: Sharpe is non-increasing in AUM across the cost grid. (d) ADV uses only data ≤ t (extend the AC-06.1.2 oracle test).
- **Effort.** S. **Dependencies.** None.
- **Risks.** Carry creates path dependence that interacts with the overlay. Document that the residual is subordinate to new targets. ADV from consolidated volume overstates auction liquidity, so default the cap conservatively.

### P7. Backtest ⇄ live-runner parity replay test
- **Rationale.** ADR-3 promises that the backtest and production use the same strategy function. That promise only matters if it is *tested*. Divergences such as different NaN handling, rounding, overlay inputs or as-of filtering are the classic source of "it worked in the backtest". Replaying the production runner over history and diffing against `run_backtest` is a direct test of that equivalence.
- **Sources.** qlib `OnlineManager.simulate` (replay the online routine over the calendar); ml4t-live `tests/contracts/test_causal_strategy_parity.py`; rust-finance `engine_consistency_check` (correlation and Sharpe delta).
- **Where.** New `tests/integration/test_live_backtest_parity.py` and a CLI command `quantfund replay --start --end` (research tooling, under `backtest/` or `live/replay.py`).
- **Interface.**
  ```python
  def replay_live(cfg: FundConfig, panel: Panel, start, end, broker_factory=ShadowBroker) -> ReplayResult  # runs run_daily per session with Panel.as_of
  def parity_report(replay: ReplayResult, bt: BacktestResult) -> dict  # max |Δweight|, order count diff, return corr, ΣΔPnL bps
  ```
- **Acceptance criteria.** On synthetic data over 500 sessions: identical target rows (|Δw| < 1e-9), identical order sets except rounding residuals ≤ 1 share, daily return correlation > 0.999, cumulative difference < 5 bps (costs identical by construction). This must run in CI.
- **Effort.** M. **Dependencies.** P4's ShadowBroker (or PaperBroker with next-open pricing).
- **Risks.** Replay speed: run_daily recomputes features on the full history every day. Cache by `Panel.as_of` hash, or use a shorter window in CI.

### P8. Implementation-shortfall journal and live-vs-backtest deviation report
- **Rationale.** Our cost model is an assumption until it is calibrated against our own fills. Slippage attribution relative to decision price (close t) and fill benchmark (open t+1) separates the overnight gap (alpha decay, not cost) from execution cost. That tells us whether to change timing or the model. Calibrating η in the sqrt-impact model from realised fills makes every future backtest more honest.
- **Sources.** QuantDinger `dry_run_deviation.py` (signal-bar close vs fill price, signed bps, latency, p90, verdict); Vibe "book that actually filled"; StockSharp `RiskSlippageRule`.
- **Where.** `quantfund/execution/journal.py` (new `tca.py`), `monitoring` alert inputs. SPEC-06 §06.9.
- **Interface.**
  ```python
  @dataclass class FillTCA: coid: str; symbol: str; side: int; qty: int; decision_px: float; arrival_px: float  # open t+1
      fill_px: float; model_cost_bps: float; realised_cost_bps: float; delay_bps: float; latency_s: float
  def tca(fills: list[Fill], orders: list[Order], panel: Panel, cost_model: CostModel) -> pd.DataFrame
  def calibrate_eta(tca_df) -> tuple[float, float]   # robust regression of realised impact on σ·sqrt(q/ADV); CI
  ```
- **Acceptance criteria.** (a) With PaperBroker at model cost, realised = model within 0.1 bp. (b) The decomposition identity holds per fill: total shortfall = delay + execution. (c) The weekly report flags a strategy whose median realised cost exceeds model by more than 2× (feeds P5's SlippageRule).
- **Effort.** S. **Dependencies.** P2 (`fills` with timestamps).
- **Risks.** Small samples give noisy η. Require ≥ 200 fills and report a CI, never auto-apply.

### P9. Lightweight experiment recorder: artifact DAG and dirty-tree capture
- **Rationale.** DSR is only honest if every trial is counted and reproducible (our SPEC-03 ledger). A git short hash doesn't reproduce a dirty tree, and analyses that silently recompute upstream artifacts break provenance. A local, file-based recorder gets most of MLflow's value without the dependency or the pickle-loading risk.
- **Sources.** qlib `MLflowRecorder._log_uncommitted_code` (git diff and cached diff), `RecordTemp.depend_cls`/`artifact_path`, `load_object(trusted=False)`; investing-algorithm-framework serialisable bundles (`blotter.SlippageModel.to_dict/from_dict`).
- **Where.** `quantfund/research/ledger.py` (extend `Trial` with `run_dir`) and new `research/recorder.py`. SPEC-03 §03.4.
- **Interface.**
  ```python
  class Recorder:
      def __init__(self, root: Path, family: str)            # runs/<family>/<run_id>/
      def log_params(self, **kw); def log_metrics(self, **kw)
      def save(self, name: str, obj: pd.DataFrame | dict, depends_on: tuple[str, ...] = ())  # parquet/json only — no pickle
      def finish(self, decision: Decision) -> Trial          # writes manifest.json: git rev, git diff sha + file, uv.lock sha,
                                                             # data snapshot id (store version), config hash, artifact DAG
  ```
- **Acceptance criteria.** (a) Re-running from a manifest on a clean checkout with the diff applied reproduces metrics to 1e-12. (b) Saving `port_analysis` without its declared `signals` dependency raises. (c) No pickle anywhere in run dirs (test greps for it). (d) Every recorder run appends exactly one ledger trial.
- **Effort.** S-M. **Dependencies.** Data store version ids (exist in SPEC-01).
- **Risks.** Disk growth from artifacts. Add retention by decision (keep promote/reject, prune explore after N days).

### P10. Static causality metadata on features and labels (window algebra)
- **Rationale.** Look-ahead is the single most common fatal backtest bug. Detecting it by tests on outputs (our oracle AC) is necessary but probabilistic. If every transform declares `(lookback, lookahead)` and composition propagates them (max of children, sum for nested rolling), then "features have lookahead 0, labels have lookahead > 0" becomes a *type-level* check at pipeline construction. The same metadata gives exact warm-up lengths, so feature stores and the live runner can load the minimal history.
- **Sources.** qlib `ops.py` `get_extended_window_size() -> (left, right)` and `get_longest_back_rolling()`; qlib `pit.py` refusal of future periods.
- **Where.** `quantfund/features/*` and `labels/*`: a decorator registering window metadata, checked in `pipeline.py` and `models/pipeline.py`. SPEC-02 gets a new §02.0.
- **Interface.**
  ```python
  @dataclass(frozen=True) class Window: lookback: int; lookahead: int = 0
  def causal(lookback: int | Callable[..., int]): ...      # decorator for feature fns; lookahead fixed 0
  def label(horizon: int): ...                              # lookahead = horizon (+1 for next-open entry)
  def required_history(specs: Iterable[FeatureSpec]) -> int
  def assert_causal(feature_specs) -> None                  # raises LookaheadError listing offenders
  ```
- **Acceptance criteria.** (a) Registering a feature implemented with `shift(-1)` but declared causal fails a generic perturbation test (perturb future rows, assert unchanged past outputs), which ties metadata to behaviour. (b) `required_history` equals the empirical first non-NaN index for every built-in feature. (c) The live runner loads exactly `required_history + buffer` sessions.
- **Effort.** M. **Dependencies.** None.
- **Risks.** Metadata drift from implementation, mitigated by the perturbation test in (a). Expanding windows (e.g. fracdiff with long memory) need a declared cap.

### P11. Fault-injecting paper venue (rejects, partials, latency, disconnects)
- **Rationale.** The OMS's PARTIALLY_FILLED, PENDING_CANCEL and REJECTED transitions and the runner's recovery logic are untested in practice because PaperBroker always fills fully and instantly. Code paths that never run in testing are the ones that fail in production.
- **Sources.** StockSharp `MarketEmulatorSettings.Failing`/`Latency`/`CheckShortable`; ml4t-live `fault_injector` hooks and the qualification "controlled faults" stage.
- **Where.** `quantfund/execution/broker.py` (`FaultyBroker` wrapper) plus `tests/`.
- **Interface.**
  ```python
  @dataclass class Faults: reject_p: float = 0; partial_p: float = 0; partial_frac: tuple[float,float]=(.2,.8)
      disconnect_on_call: int | None = None; crash_after: str | None = None   # e.g. "submit:3" raises SystemExit mid-basket
      seed: int = 0
  class FaultyBroker(Broker):
      def __init__(self, inner: Broker, faults: Faults)
  ```
- **Acceptance criteria.** Seeded soak: 1,000 simulated sessions with reject_p=0.05, partial_p=0.2 and random crash points. There must be no duplicate coid at the venue, no unreconciled break that preflight misses, the kill switch must trip on reject streaks (P5), and every OMS terminal state must be reached at least once.
- **Effort.** S. **Dependencies.** P1-P3, P5.
- **Risks.** None material. It is test infrastructure.

### P12. Broker decorator chain (Journaling → Risk → Venue) and a target-position controller
- **Rationale.** Safety properties should be impossible to bypass. If journaling and pre-trade risk live in the runner, any new caller (CLI flatten, notebook, future intraday loop) can skip them. Wrapping the venue adapter puts the checks on the only path to the venue. A per-symbol target controller (target, tolerance, max retries) turns "targets − positions → orders" into a convergent loop that handles residuals, partials and cancels uniformly.
- **Sources.** StockSharp `MessageAdapterWrapper` chain (`RiskMessageAdapter`, `CommissionMessageAdapter`, `HeartbeatMessageAdapter`, `OfflineMessageAdapter`) and `PositionTargetManager`; ml4t-live `SafeBroker(broker, config)`.
- **Where.** `quantfund/execution/` (`SafeBroker`, `TargetController`); the runner holds only a `SafeBroker`. SPEC-06 §06.6.
- **Interface.**
  ```python
  class SafeBroker(Broker):
      def __init__(self, inner: Broker, journal: Journal, limits: RiskLimits, kill: KillSwitch, rules: list[RiskRule])
  class TargetController:
      def __init__(self, broker: SafeBroker, tolerance_shares: int = 0, max_retries: int = 2)
      def set_targets(self, target_shares: dict[str, int], decision_date: str) -> list[BrokerOrder]  # cancels stale working orders whose direction conflicts
      def status(self) -> dict[str, Literal["reached","working","failed"]]
  ```
- **Acceptance criteria.** (a) Static test: no module except `execution/safe.py` imports a concrete venue adapter's `submit`. (b) A FLATTEN from the CLI goes through SafeBroker and is journaled. (c) With FaultyBroker partials, TargetController reaches the targets within `max_retries` sessions or reports `failed`.
- **Effort.** M. **Dependencies.** P1, P2, P5.
- **Risks.** Double-counting between the runner's basket checks and SafeBroker's per-order checks. Do basket checks once in SafeBroker (`submit_basket`), not twice.

### P13. Paper-qualification checklist as an executable gate before LIVE
- **Rationale.** The first live day is when unknown adapter behaviour surfaces. A scripted, repeatable paper lifecycle moves those surprises to a zero-cost environment and leaves evidence for the promotion record. The minimum lifecycle: identity, read paths, rejected unsupported type, one-share tagged limit, ACK, reconnect and reconcile, cancel, fresh-process reconcile.
- **Sources.** ml4t-live `docs/qualification.md`, `docs/claim-evidence.md`.
- **Where.** `scripts/qualify_broker.py` and the `05_operations.md` "Going live" checklist. P4's Approval for LIVE references the qualification report hash.
- **Interface.** `quantfund qualify --broker ib --mode paper --out reports/qual_<date>.json`, which produces a JSON report of each step with pass/fail and broker ids.
- **Acceptance criteria.** The report must exist and pass for the adapter version (hash of the adapter module) referenced in the LIVE approval, and preflight checks it.
- **Effort.** S per adapter (after the adapter exists). **Dependencies.** P2, P4.
- **Risks.** Paper venues differ from live (fill model, borrow availability). Qualification proves plumbing, not execution quality; P8 covers the latter.

### P14 (data layer, lower priority). Bitemporal PIT schema for slow data
- **Rationale.** When we add fundamentals or estimates, values have both a period (fiscal quarter) and an observation time (filing or revision). Storing only one of them either leaks the future (period-indexed) or loses restatement history.
- **Sources.** qlib `pit.py` (`<observe_time, period_time, value>`, operator `P`, refusal of future periods) and `PITProvider`.
- **Where.** SPEC-01 extension: `data/pit.py`, a long table `(symbol, field, period_end, available_at, value, revision)`.
- **Interface.** `pit_as_of(table, as_of: Timestamp, field, periods_back=0) -> pd.Series[symbol]`, which takes the latest revision with `available_at ≤ as_of` for the most recent period known at `as_of`.
- **Acceptance criteria.** A restated value never appears before its restatement `available_at`. A TTM sum uses only periods known at `as_of`.
- **Effort.** M. **Dependencies.** A fundamentals vendor (out of v1 scope).
- **Risks.** Vendor data often lacks true filing timestamps. Apply a conservative fixed lag (e.g. 45/90 days) when `available_at` is missing, and flag it.

---

## 4. Do NOT adopt

| Item | Source | Reason |
|---|---|---|
| Async event loop plus worker-thread engine and streaming feeds | ml4t-live `engine.py`, `feeds/*` | Built for bar streams. A daily post-close batch is simpler, easier to reason about and fully covered by a synchronous runner. Concurrency adds failure modes with no benefit at our frequency. |
| Instant shadow fills at snapshot price, no costs | ml4t-live `VirtualPortfolio.process_fill` | It inflates shadow P&L, which is the evidence we would promote on. Shadow must use next-open fills and our cost model (P4). |
| Quadratic-in-participation impact rate (cubic dollar cost) | qlib `Exchange._calc_trade_info_by_order` | It contradicts the empirical square-root law and understates small-order costs while exploding large ones. Keep ADR-7. |
| qlib `.bin` store, qlib-server client/socket data server, MLflow recorder | qlib `data/storage`, `data/client.py`, `workflow/recorder.py` | Our Parquet/DuckDB store with `available_at` is PIT-correct and inspectable. MLflow plus pickled artifacts is a heavy dependency and an unpickling attack surface. Take the ideas (P9, P10), not the stack. |
| Full-amount limit fills on touch (low ≤ limit) | investing-algorithm-framework `order_backtest_service.has_executed` | It ignores queue priority, volume and adverse selection, and systematically flatters limit-order strategies. |
| Same-bar close execution in RL environments | FinWorld `environment_general_trading.step` | Decision and fill on the same observed close is optimistic look-ahead for non-MOC execution. Our next-open semantics are non-negotiable. |
| Backtests that call live signal generators inside a historical loop | openquant `strategies/base.py::backtest` | This is direct look-ahead. Our strategy functions must only ever receive `Panel.as_of(t)`. |
| In-sample portfolio "backtests" and GA keyword or threshold mining without hold-out | eiten `backtester.back_test`; Hedge_Fund_Algo `Sentiment_Optimizer.py`, `optimizer_long.py` | Pure overfitting. Any search must be ledgered and deflated (DSR/PBO). |
| Tiered "ratchet" stops and daily "harvest mode" take-profit | Hedge_Fund_Algo README | Path-dependent rules tuned in-sample with no evidence, which truncate the right tail. If ever considered, it goes through the ledger like any other strategy. |
| Time-based or random client order ids | Hedge_Fund_Algo (`int(time.time())`), QuantHedgeFund (none) | They defeat idempotent retry. Keep deterministic `sha1(strategy|symbol|date|version)`. |
| rust-finance "probability_of_backtest_overfitting" | `crates/backtest/src/robustness.rs` | Mislabeled: fixed alternating splits with stateful strategy carry-over, not CSCV. Keep our own PBO/DSR. |
| LLM-generated strategy code deployed to paper or live; agent tools that place orders | QuantDinger, QuantHedgeFund `llm/strategy_generator.py`, Vibe MCP live tools | Violates ADR-9 ("agents propose, deterministic systems dispose"). The mandate *gate* idea is fine (P4), the agent-as-trader is not. |
| Per-order sequential risk checks for baskets | QuantHedgeFund `_validate_risk`, most repos | Our basket-level check (AC-06.5.2) is strictly better for dollar-neutral books. Don't regress. |
| Prefect/Luigi/Celery orchestration | QuantHedgeFund, QuantDinger | One cron job, an external watchdog and an idempotent runner are enough for a daily job. Orchestrators add moving parts and state. |
| C#/Rust rewrites, exchange-protocol crates (ITCH/OUCH/Pillar/FIX) | StockSharp, rust-finance | Not needed at daily frequency, and unmaintainable for our team. Take concepts only. |

---

## 5. Answer to the focus question

**Broker protocol.** Adopt P2:
- `mode` and `assert_mode`;
- `capabilities()`;
- `account()` snapshot;
- `positions()` raising on a stale snapshot;
- `open_orders()`;
- `get_order(client_order_id)`;
- `submit -> BrokerOrder`, contract-validated;
- `cancel(coid) -> bool`;
- `fills(since)`.

Adapters subscribe before they snapshot and invalidate the snapshot on any error.

**OMS.** Keep our state machine. Feed it from broker order and fill events, and wire it into a `TargetController` behind a `SafeBroker` decorator (P12). Risk checks reserve working orders (P5).

**Live runner.**
- Hold a writer lock.
- Journal every step with a hash-chained WAL. Each intent is recorded before its side effect, and "accepted but unrecorded" is never retried blindly (P1).
- Use fill-aware expected-position reconciliation (P3).
- Run under a stage- and TTL-checked approval, starting in shadow mode (P4).
- Before LIVE, require a qualified adapter (P13).

**Backtester.**
- Add a participation cap with residual carry and minimum commission (P6).
- Prove parity with the runner by replay (P7).
- Calibrate costs from live TCA (P8).
