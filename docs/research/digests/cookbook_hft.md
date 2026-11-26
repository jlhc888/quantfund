# Digest: Python for Algorithmic Trading Cookbook (2nd ed) + Early-Access HFT / Beginners / Hands-on chapters

Sources:
- (A) Jason Strimpel, *Python for Algorithmic Trading Cookbook*, 2nd ed. Preface, ch1-15 (the Index was skimmed).
- (B) Early-access drafts: *Developing High-Frequency Trading Systems* 2nd ed (Sewell, Ghosh, Rossier, Donadio) ch1-4; *Algorithmic Trading for Beginners* ch1-2; *Hands-on Financial Trading with Python* 2nd ed ch1-3.

Everything below is paraphrased. Code is described rather than reproduced. Defaults are the book's own values, not recommendations, unless a line says otherwise.

---

## 1. Thesis bullets per book

**Python for Algorithmic Trading Cookbook (Strimpel)**
- The full retail-to-professional pipeline can be built from free or cheap Python tooling: OpenBB/FMP for data → Parquet/Polars/DuckDB/ArcticDB for storage → factors (PCA, regression, Fama-French, Zipline Pipeline) → VectorBT (fast sweeps) and Zipline (realistic event-driven backtests) → Alphalens (is the signal predictive?) and Pyfolio (is the strategy any good?) → an IB API app for live execution.
- Research data must be versioned and point-in-time. The book uses ArcticDB's immutable versions and `as_of` reads so that a backtest can be reproduced exactly.
- Evaluate the factor separately from the strategy. A factor gets IC, quantile spreads, decay and turnover. A strategy gets Sharpe, drawdown, exposures and round trips.
- Live trading is a thin, modular layer: `app.py / client.py / wrapper.py / contract.py / order.py / utils.py`, built on IB's request→callback model. Portfolio-target order methods modeled on Zipline (`order_target_percent` and similar) connect backtest semantics to live execution.
- Use speed tools (Polars, DuckDB, Numba, GPU) only when data size justifies them, and benchmark first. GPUs are slower than CPUs below roughly 100k rows.

**Developing High-Frequency Trading Systems (Donadio et al.)**
- A trading system is a pipeline on the critical path: gateways → book builder → strategy (signal + execution) → order manager/OMS → gateways. Command-and-control, position server, logging, viewers and news sit off the critical path.
- The design depends on the asset class, the number of symbols and venues, the strategy horizon and the number of users/strategies. HFT sits at the extreme where tick-to-trade latency is the core metric.
- Knowing the venue (matching algorithm, priority rules, fees, order types, speed bumps) is part of strategy design. The same strategy must be re-parameterized for each venue.
- Measure latency as a distribution (tails such as p99.9), across every stage, with consistent clocks. What is not measured cannot be optimized.
- Isolate strategies: one process each, crash containment, and canary or shadow deployments. Run with small capital first and keep kill switches.

**Algorithmic Trading for Beginners (ch1-2)**
- Algorithmic trading means explicit, testable rules executed consistently. It is not a profit guarantee, not the same thing as HFT, and not set-and-forget. Automation amplifies discipline and mistakes equally.
- Clarity beats cleverness: turn opinions into measurable hypotheses. Responsibility moves to design and evaluation.

**Hands-on Financial Trading with Python (ch1-3)**
- Process over prediction. The workflow is idea/hypothesis → data → preparation → EDA → strategy engine (outputs a time series of weights) → evaluation → realistic backtest → deployment and notifications.
- The biggest risk is misunderstanding how a strategy behaves. Know its downside profile (VaR, max drawdown) and evaluate it in the context of the whole portfolio, without mental accounting.
- Data is 60-80% of the work. Check providers for accuracy, consistency, completeness, timeliness and documentation. Know the biases (survivorship, lookahead, selection, backfill), the difference between adjusted and raw prices, and point-in-time vintages.
- Code discipline: small typed functions, no global parameters, `.shift(-1)` treated as a "loaded gun", `cumprod` rather than `cumsum`, `join(how=...)` rather than blind `concat`, and verifying anything AI-generated.

---

## 2. Per-chapter notes: Cookbook

### Preface
- 68 recipes; 51 notebooks; 17 incremental IB app directories. Pinned stack: Python 3.11, Polars 1.35, DuckDB 1.4, ArcticDB 5.1, VectorBT 0.28, Zipline Reloaded 3.1.1, Alphalens Reloaded 0.4.6, Pyfolio Reloaded 0.9.9, ibapi, empyrical, exchange_calendars, RAPIDS.
- Pinning versions is itself a lesson: the LLM and agent libraries change fast, and the book pins them deliberately.

### Ch1: Free market data (OpenBB, pandas_datareader)
- OpenBB is one namespaced interface over many providers (`obb.equity.price.historical`, `obb.derivatives.futures.curve/historical`, `obb.derivatives.options.chains`, `obb.equity.compare.groups` for Finviz screens). A `provider=` argument switches source, and API keys live in OpenBB Hub.
- Data differs across sources because of sourcing and corporate-action adjustment methods. Never assume two vendors agree.
- Futures: continuous series are fine for backtests, but basis and roll traders need individual expiries. The book stitches individual CL December contracts into a term-structure history. Roll choice (fixed date or open-interest based) is a strategy decision.
- Options: a full chain for SPY is around 10k contracts (CBOE, free). Chains come back with Greeks. A single historical contract uses an OCC-style symbol. Pitfall: expired contracts error out.
- Fama-French factors come via `pandas_datareader` (297 datasets, including regional 3-factor sets). SMB, HML and Rm-Rf are defined. Multi-table datasets are returned as dicts keyed 0..n plus `DESCR`.
- Alternative data (satellite, web traffic, reviews) is acknowledged but out of scope.

### Ch2: pandas fundamentals for market data
- Index types: Datetime (`tz_localize` attaches a zone and `tz_convert` changes it), Period, and MultiIndex (date × symbol, or expiry × strike × type for options).
- Label slicing includes the end label; positional slicing excludes it. `df[["col"]]` returns a DataFrame and `df["col"]` a Series.
- Simple returns aggregate across assets (portfolio = weighted sum). Log returns add across time. Daily differences between the two are small. `pct_change(periods=n)` and `freq="ME"` give calendar-aligned returns.
- Volatility: standard deviation × √252 for daily data and × √12 for monthly. Rolling windows give vol through time.
- Use `resample` to aggregate (OHLC, sum) and `asfreq` to re-index without aggregating.
- Missing data comes from closures, availability gaps, delistings and granularity. Pitfall: backfilling can introduce lookahead. Interpolation methods exist for things like volatility surfaces.
- `apply` is slow. Prefer vectorized operations and groupby/transform. Example: a z-score within each expiry group.
- Straddle pricing is a join of the call and put chains on strike and expiry.

### Ch3: Parquet, Polars, DuckDB, DuckLake
- **Ingest:** FMP bulk endpoints (prices for 58k+ tickers, fundamentals by statement/year/period). Keep the API key in `.env` (python-dotenv). Converting CSV to Parquet with Polars was about 3× faster to read. `scan_csv` → `sink`/stream to a single Parquet without loading everything into memory.
- **Async download pattern** (directly reusable):
  - `asyncio.Semaphore(CONCURRENCY)` caps requests in flight.
  - A rate limiter (lock plus `next_request_time` plus DELAY), or a smoother token-style class with `min_interval = 60/calls_per_minute`, enforces the vendor limit (FMP: about 3,000 per minute).
  - The aiohttp `TCPConnector(limit=CONCURRENCY)` uses explicit timeouts (connect 10s, read 60s).
  - `asyncio.as_completed` processes results in completion order.
  - Each result is written incrementally with a `pyarrow.ParquetWriter`, which requires a stable schema, so the code forces Float64 via `schema_overrides` to avoid int overflow and inference drift.
  - Errors are caught per symbol, so one failure does not kill the job. A tqdm bar tracks progress, and attempted and successful symbols should be counted separately.
  - `nest_asyncio` is needed inside notebooks. A full-universe download took about 35 minutes.
- **Cleaning pipeline as a single Polars LazyFrame:**
  1. Rename columns to snake_case.
  2. Restrict to US tradeable common stocks and ETFs with a symbol grammar (1-5 letters plus an optional class suffix). Exclude warrants (W/.WS/.WT), units (U/.U), rights, ADR/foreign conventions (5+ letters ending Y/F), preferreds and test symbols.
  3. Cast types: dates to ns datetime, prices to Float64, volume capped at the int max.
  4. Upper-case symbols.
  5. Drop rows where all OHLC values are null.
  6. Apply a two-path missing-data policy. For "liquid" rows (close > $5 and volume > 100k), missing OHLC means bad data, so drop the row. For illiquid names, forward-fill OHLC per symbol. Fill missing volume with 0.
  7. `collect(engine="streaming")` reduced 221M rows to 65M in 9s; `engine="gpu"` took 3s.

  The author warns that ticker heuristics are naive. A production system should track the economic entity's lifecycle (ticker changes, bankruptcies with the .Q suffix, M&A, spin-offs).
- **DuckDB:** in-process SQL with `con.register("prices", polars_df)` and `.pl()` back to Polars. Window functions (`AVG() OVER (PARTITION BY symbol ORDER BY date ROWS 19 PRECEDING)`) compute rolling stats. `HAVING COUNT(*) > 1000` filters out thin histories. Joining against a "qualified symbols" table is an efficient way to apply multi-step universe filters.
- **DuckLake:** attach a catalog (`ducklake:catalog.duckdb`), create schemas (`market`), and `CREATE TABLE ... AS SELECT * FROM read_parquet(..., union_by_name=True)`. This gives SQL tables over plain Parquet with schema and catalog management. Partitioning by year or symbol lets queries skip directories. The project is young.

### Ch4: Visualization
- pandas `.plot` backends (Matplotlib/Plotly), scatter matrix, bootstrap plots.
- Animated yield curve, colored when inverted (30-year vs 3-month).
- Implied-vol surface: pivot strike × DTE → `plot_surface`. Skew runs across strikes and term structure across expiries.
- Seaborn: monthly return box plots, joint plots with regression, a masked correlation heatmap of the Dow 30.
- A Plotly Dash PCA app (tickers, component count, dates) was the first "app.py run from CLI" pattern. Visualization is the first step of research and is also where monitoring dashboards begin.

### Ch5: Quantamental research DB with ArcticDB (Man Group)
- **Why ArcticDB:** versioned, immutable DataFrame storage. Every write, append or update creates a new version, and `as_of=version` reads give reproducible, bias-free history ("time travel"). It handles very wide sparse frames (23k+ symbol columns) through internal column segmentation and compression, with backends LMDB (local, memory-mapped) or S3.
- **Operations:**
  - `write` with a metadata dict (source, ingest date, notes) gives an audit trail linking each backtest to a data version.
  - `append` adds only new dates, which suits daily ingestion.
  - `update` overwrites overlapping date ranges for corrections or restatements.
  - `read(columns=[...])` pulls subsets.
  - Storage cost: a wide close-price matrix took 10GB+.
- **QueryBuilder** pushes filters and groupbys down to storage. Example: options IV skew by strike for one expiry and a delta band, or volume by expiry. A 2.37M-row options set was ingested in about 75ms after a Polars read.
- **Rolling beta:** β = Cov(Ri, Rm) / Var(Rm) over 130 days (about 6 months). Shorter windows (21d) are noisy but responsive; 252d is stable but lags. Comparing windows shows whether beta depends on the regime. Jensen's α = Ri − [Rf + β(Rm − Rf)]. Prices are forward-filled across regional holidays before computing returns.
- **Buffett-style screen** on FMP bulk ratios stored as `financial_ratios/{year}`:
  - debt/equity < 0.5
  - current ratio between 1.5 and 2.5
  - P/B < 1.5
  - ROE > 8%
  - ROA > 6%
  - interest coverage > 5

  The extension joins growth tables (ROE, revenue, FCF growth) to require improving fundamentals. Fundamentals are revised often, so versioning matters even more for them.

### Ch6: AI / agentic research (LangChain, LlamaIndex, Claude)
- RAG equity analyst: PDF loader → chunks → ChromaDB embeddings → retriever tool → ReAct agent. Temperature 0.1 for factual work. One vector store per company for comparisons. Persist stores to disk. Raise top-k when a ratio spans several statements.
- Code-interpreter agent (sandboxed execution, self-debugging from tracebacks). The system prompt must force tool use; `max_tokens` is set high enough to avoid truncated code.
- Multi-company workflow: parallel parse steps (LlamaExtract into Pydantic schemas) → parallel model steps → `collect_events` synchronization → comparison. Validate extracted numbers against known figures. Keep modeling assumptions per sector.
- Multi-agent report: Research → Write → Review loop with shared state, persistence and checkpoints. Paper-to-code agent.
- Stance: these tools speed up research and are not decision makers. Verify their output before it enters trading systems.

### Ch7: Alpha factors
- **PCA** on returns (sklearn, `n_components=3`): explained variance plus loadings give statistical risk factors and asset exposures. Factor returns = X · componentsᵀ. In the example, gold miners carried higher PC exposure than healthcare stocks.
- **Beta hedge:** OLS with a constant, portfolio on SPY. Short β×SPY so returns become α + βM − βM = α. Always include the intercept. Information ratio = mean(active return) / std(active return). In the example the hedged portfolio had the better IR.
- **Fama-French exposure:** resample to monthly, using `to_period` to align with FF. Regress active returns on SMB and HML. A 12-month `RollingOLS` with confidence bands shows how exposures drift. Marginal contribution to active risk: MCAR_i = β_i·Σ_j β_j Cov(F_i, F_j) / σ²_active. In the example SMB and HML explained only about 0.7% of active risk.
- **Volatility as a factor (low-vol anomaly):** Parkinson vol = sqrt[(1/(4 ln 2))·mean(ln(H/L)²)·252], window 14. Require at least 2 years of history per ticker. Historical returns are pct_change over [1, 5, 10, 21, 42, 63]. Forward targets are the same returns shifted back (−t), and they are for evaluation only. Spearman IC of factor against 1-day forward return was 0.038 with p = 0.016. A statistically significant IC can still be economically tiny.
- **Zipline Pipeline factor ranking:** a bundle (free Quandl/Nasdaq Data Link, about 3,000 US stocks through 2018), `USEquityPricingLoader` and `SimplePipelineEngine`.
  - Custom 12-1 momentum, vol-scaled: [(P−21 − P−252)/P−252 − (P−1 − P−21)/P−21] / std(126-day returns), window 252.
  - Pipeline columns: factor, `top(50)` longs, `bottom(50)` shorts, `rank()`.
  - Screen: `AverageDollarVolume(30).top(100)`.
  - Built-in factors include EWMA, Bollinger, VWAP, AnnualizedVolatility and MaxDrawdown.

### Ch8: Vectorized backtesting (VectorBT)
- It is fast because it uses pandas, NumPy and Numba JIT. The core is `vbt.MA.run` → `ma_crossed_above/below` → `Portfolio.from_signals(price, entries, exits, fees, freq)`. Always compare against buy-and-hold.
- `rolling_split(n, window_len, set_lens, left_to_right)` creates many in-sample and out-of-sample splits, and parameter grids broadcast over MultiIndex columns.
- **Walk-forward test (key pattern):**
  1. Use 30 splits, each about 2 years, with 180 days held out for testing.
  2. Grid over MA windows 10-40 (`run_combs`, r=2), with direction "both".
  3. Pick the best in-sample Sharpe per split and apply it out of sample.
  4. Run a one-sided `ttest_ind(OOS, IS, alternative="greater")`.

  The result was t ≈ −1.09 and p ≈ 0.86: OOS was worse, so the strategy is overfit. Walk-forward uses time-ordered splits, never shuffled folds.
- VectorBT Pro adds threaded data pulls, an IndicatorFactory for custom Numba indicators (SuperTrend: median price ± multiplier×ATR, using TA-Lib MEDPRICE/ATR, period 7 / mult 3 defaults), parameter heatmaps of Sharpe, stop laddering, order delays and optimizer integrations. Fees were set at 0.1%.

### Ch9: Event-driven backtesting (Zipline Reloaded)
- Event-driven is slower but models sequencing, conditional orders, slippage and state. It suits path-dependent logic and large-universe portfolio construction.
- **Structure:**
  - `initialize(context)` attaches the pipeline and runs `schedule_function(rebalance, date_rules.week_start(), time_rules.market_open(), calendar=US_EQUITIES)`.
  - `before_trading_start` caches `pipeline_output` in `context`.
  - `rebalance` computes longs, shorts and divest = held − (longs ∪ shorts). Order execution goes through `exec_trades`, which checks `data.can_trade` and `get_open_orders` before calling `order_target_percent`.
  - `analyze(context, perf)` runs post-run reporting and can trigger alerts.
  - `record()` adds custom columns.
  - `run_algorithm(start, end, capital_base=100k, bundle, benchmark_returns)`.
- **Realism defaults:**
  - `commission.PerShare(cost=0.00075, min_trade_cost=0.01)`
  - `slippage.VolumeShareSlippage(volume_limit=0.0025, price_impact=0.01)`
- **Pitfalls:**
  - The pipeline `screen` is applied after top/bottom selection, so you get fewer than N names.
  - Zipline's Sharpe uses an expanding window, so early values are unstable. Use Pyfolio for rolling Sharpe.
  - The free bundle carries survivorship and coverage limits. Norgate (about 20k US equities, delisted names included, point-in-time index membership) was the premium path.
- **Mean-reversion factor:** z-score of the last monthly return against its 12-month history. Buy the most oversold and short the most overbought. Rebalance weekly. Benchmark the S&P 500 so Zipline reports rolling α/β.

### Ch10: Factor evaluation (Alphalens Reloaded)
- **Prep:** extract prices (wide, date × symbol) and the factor (stacked MultiIndex date/asset) from the Zipline `perf` output. Normalize timestamps to midnight and keep tz. Then call `get_clean_factor_and_forward_returns(factor, prices, periods=[5,10,21,63], quantiles=5)`.
  - Key arguments: `groupby` (sector neutral) / `by_group`, `bins` vs `quantiles`, `filter_zscore` for outliers, `max_loss` (tolerated share of dropped data), `zero_aware`.
- **IC:** Spearman rank correlation of factor against forward returns, per date and per horizon (`factor_information_coefficient`, `mean_information_coefficient`). Plot IC by horizon to see decay, and plot IC over time with a 1-month MA, or resample to quarterly means. Rules of thumb: IC 0.05 is good and 0.10 is excellent. Fast decay means a short-lived signal and requires short holding periods.
- **Returns:** `factor_returns` (factor-weighted, or `equal_weight=True`), `factor_cumulative_returns` (`demeaned` per group), `mean_return_by_quantile` (should be monotonic), `compute_mean_returns_spread` (top − bottom, resampled monthly) and `factor_alpha_beta` (regress factor portfolio returns on universe mean returns; annualized).
- **Turnover:** `quantile_turnover` is the share of names in a quantile that were not there last period. `factor_rank_autocorrelation` is the Spearman correlation of ranks between t and t−1. High autocorrelation means stable ranks, low turnover and low costs. Pitfall: with a weekly rebalance, daily autocorrelation sits at about 1 between rebalances.

### Ch11: Strategy evaluation (Pyfolio Reloaded)
- **Prep:** `extract_rets_pos_txn_from_zipline(perf)`. Convert Equity objects to string symbols. Build a sector map (OpenBB screener, with "Unknown" fallback) and a benchmark (SPY returns, UTC).
- **Performance:** `plot_rolling_returns`, `show_perf_stats(..., live_start_date=)` splits backtest and live stats, plus monthly heatmaps, annual returns and return quantiles.
- **Metric definitions:**
  - Calmar = CAGR / maxDD.
  - Omega = sum of gains above a threshold / |sum of losses below it|. Use it when returns are skewed.
  - Skew and kurtosis.
  - Daily VaR = −quantile(returns, 5% or 1%). The author recommends CVaR, which Pyfolio does not compute.
  - Gross leverage = Σ|positions| / NAV.
- **Risk:** drawdown periods, underwater curve, worst-N drawdowns table (peak, valley, recovery, duration), rolling vol and rolling Sharpe (window 66), rolling beta, and stress-event windows (`extract_interesting_date_ranges`).
- **Holdings and exposure:** daily holdings count, long/short counts, gross leverage, long/short/net exposure, top positions (concentration) and sector allocations.
- **Costs and capacity:** `plot_turnover`, `plot_slippage_sensitivity` (returns as a function of per-dollar slippage), `plot_capacity_sweep` (Sharpe as a function of starting capital).
- **Round trips:** open and close matched per asset. Stats: % profitable, win/loss counts, profit factor (Σ wins / |Σ losses|), duration. Can be aggregated by sector.
- Theme: no single metric is sufficient. Use a composite view.

### Ch12: IB API setup (architecture)
- **TWS configuration:** enable ActiveX/socket clients, optionally Read-Only API (a safety switch), localhost-only. Port 7497 is conventionally paper and 7496 live (the book is loose on which is which, so verify). Live use requires an IBKR Pro account; the demo account has no market data. IB Gateway, the headless alternative, is not covered.
- **Architecture:** asynchronous request → callback. `EClient` sends requests; `EWrapper` receives callbacks. The app class inherits both (`IBWrapper.__init__(self)`, `IBClient.__init__(self, wrapper=self)`), calls `connect(ip, port, client_id)` and then runs `self.run` (the message loop) in a daemon thread. The main thread stays free for strategy logic. "Error" code −1 farm-connection messages are informational.
- **Module layout:** `app.py` (orchestration and main), `client.py` (request wrappers that return DataFrames), `wrapper.py` (callbacks that store into dicts keyed by reqId), `contract.py` (factories), `order.py` (factories), `utils.py` (constants such as TRADE_BAR_PROPERTIES, default request IDs, the Tick dataclass).
- **Contract:** symbol, secType (STK/OPT/FUT/BAG), exchange (SMART), currency, lastTradeDateOrContractMonth, strike, right, multiplier, localSymbol, primaryExchange, conId (IB's unique ID, obtained via `reqContractDetails`). Pitfall: expired futures and options contracts are reported as "not found", so roll expiries in code.
- **Order:** orderId, action, totalQuantity, orderType (MKT/LMT/STP; also trailing stops), lmtPrice, auxPrice (stop price), tif, outsideRth, account. Market orders are dangerous in illiquid names.
- **Historical data:** `reqHistoricalData(reqId, contract, endDateTime="", durationStr, barSizeSetting, whatToShow="MIDPOINT"/TRADES/BID/ASK..., useRTH=1, formatDate=1, keepUpToDate=False)`. The `historicalData` callback appends bar tuples per reqId. The client sleeps 5s, then builds the DataFrame and parses intraday and daily formats differently. Pitfall: fixed sleeps do not guarantee completeness; use the `historicalDataEnd` callback or events. A `get_historical_data_for_many` helper loops over contracts and pivots.
- **Snapshot:** `reqMktData(snapshot=True, genericTickList="")` → `tickPrice` stores {tick_type: price}. Sleep 5s and cancel to free the reqId. Tick type 4 is last price.
- **Streaming:** `reqTickByTickData(tickType="BidAsk"|"Last"|"AllLast"|"MidPoint", numberOfTicks=0, ignoreSize)` → `tickByTickBidAsk` stores the latest tick and sets a `threading.Event`. A generator yields Tick objects whenever the event fires.
- **Persistence:** SQLite (`isolation_level=None` for autocommit) table `bid_ask_data`, written by `stream_to_sqlite` for 23,400s (6.5h) plus a 10s buffer. This is per-tick autocommit and fine at low volume. Batch for anything bigger.

### Ch13: Orders, positions, portfolio
- **Order IDs:** `nextValidId` callback gives a per-connection starting ID. The client increments it for each order (the book calls `reqIds(-1)`). Up to 32 client connections can run in parallel, so IDs and clientIds keep things traceable.
- **Order lifecycle callbacks:** `orderStatus` (status, filled, remaining, avg price), `openOrder` (working orders), `execDetails` (fills). In production these should drive risk updates, the position book and alerts, not just printing. Modify an order by re-calling placeOrder with the same ID; cancel with `cancelOrder`.
- **Account:** `reqAccountUpdates(True, account)` → `updateAccountValue(key, value, currency, account)`, about 157 keys: NetLiquidation, AvailableFunds, BuyingPower, EquityWithLoanValue, CashBalance, Realized/UnrealizedPnL, margin fields (suffix -S securities / -C commodities). Specify the account explicitly in multi-account setups.
- **Positions:** the same subscription triggers `updatePortfolio` (position, market price/value, avg cost, PnL) keyed by symbol.
- **PnL:** `reqPnL(reqId, account, "")` → `pnl(daily, unrealized, realized)`. Account-window and Portfolio-window PnL update at different times, so the figures can differ; the reset schedule is in the TWS global configuration.
- The "Managing orders once they're placed" recipe is listed in the TOC but its body is missing from the provided text.

### Ch14: Live deployment
- **Real-time KPIs:** IB does not provide portfolio returns, so poll PnL on a second thread (minimum interval ≥ 3s, because IB updates about every 3s and `get_pnl` waits 2s) and convert to a returns series via pct_change. The app now starts two daemon threads: the message loop and the returns streamer (5s).
- empyrical-reloaded supplies cumulative returns, max drawdown, Omega, CVaR (5% tail, converted to dollars via NetLiquidation), Calmar, Sortino, downside risk, tail ratio, stability and excess Sharpe. Pitfall: empyrical annualizes assuming daily data, so for intraday series compute volatility (ddof=1) and Sharpe manually.
- The purpose is to explain live-versus-backtest deviations, which the author says is what professionals spend most of their time on.
- **Target-based order API** (copied from Zipline semantics):
  - `order_value(contract, type, $)`: qty = $ / (last price × multiplier, default 1).
  - `order_target_quantity`: delta = target − current position.
  - `order_percent`: $ = NetLiq × pct.
  - `order_target_value`.
  - `order_target_percent`.

  Each helper fetches the last price via snapshot (tick 4), positions via account updates and NetLiq, then sets BUY or SELL from the sign of the delta. This is the bridge from portfolio weights to orders.
- **Monthly factor strategy:** run after the close on a periodic schedule. Use the exchange_calendars XNYS session offset (−252) for the lookback. Ingest the Norgate bundle (about 30 min), run the pipeline for today, select longs and shorts, set equal weight = 1/(2·top_n), and call `order_target_percent(±weight)` per name. Add an ADV screen (21-day); it applies after ranking.
- **Options combos:** `reqContractDetails` → conId → `ComboLeg(conId, ratio, action, exchange)` → BAG contract (symbol "USD", currency USD, exchange SMART). Example: long straddle, short iron condor. Model the combo in the TWS Strategy Builder first. Use limits, not markets, for options.
- **Intraday mean reversion (crack spread vs PSX):** every 60s, pull 1-min bars for 1 week for PSX, HO, RB and CL.
  - crack = HO + 2·RB − 3·CL.
  - Take the rolling 60-period percentile rank of the crack and of PSX.
  - rank_spread = refiner_rank − crack_rank, then its rolling z-score.
  - Below −threshold and flat: buy 10. Above +threshold and flat: sell 10. Flatten when the signal crosses 0.
  - IB lacks a native 3-leg intercommodity crack spread, so the strategy trades the equity leg.
- Logging, scheduling (cron or daemons), reconnects and IB Gateway automation are not covered. These are gaps you have to fill yourself.

### Ch15: GPU (RAPIDS)
- `python -m cudf.pandas` gives zero-code pandas acceleration with CPU fallback, via a proxy-module import hook. 267M rows / 86k symbols ran 6.8× faster. Speedup falls to parity at around 1M rows and turns negative below about 100k. The explicit cuDF API avoids proxy overhead.
- `python -m cuml.accel` accelerates sklearn: Random Forest plus KMeans (20 regimes, 50 inits) on 2M rows ran 39×. Features were 1-day returns and lags, the target the next-day return, clipped to ±10. When cudf.pandas and cuml.accel are combined, data stays on the GPU.
- `NX_CUGRAPH_AUTOCONFIG=True` accelerates NetworkX. A correlation network of the top 10k stocks (|ρ| > 0.3, about 7.2k nodes and 1.27M edges) ran Louvain communities, PageRank and betweenness 23.8× faster. Uses: data-driven sectors, systemic-importance features, hedge pairs.
- **Mean-CVaR with CVXPY + cuOpt:**
  - Rockafellar-Uryasev LP. Variables: w, γ (VaR) and scenario slacks s.
  - Objective: max μᵀw − λ·(γ + Σs/((1−α)N)), with α = 0.95 and λ = 5.
  - Constraints: Σw = 1, 0 ≤ w ≤ 0.10, s ≥ 0, s ≥ −Rw − γ.
  - Data: 50 assets selected from the top 200 by volume with 80% history, returns clipped to ±0.5, 7,877 scenarios. Solved in about 0.5s, giving 32 positions.
  - GPU helps only at large scale.

---

## 3. HFT book: components and lessons for a lower-frequency fund

### Ch1: Fundamentals
- History: Instinet (1969), NASDAQ (1971), Island/Archipelago ECNs, Reg NMS (2007). A handful of firms now do about 50-60% of US equity volume. More than 50 US dark pools carry about 15% of volume. Off-exchange trading exceeded 50% in some months of 2024.
- HFT prerequisites: fast single-core compute, co-location, low latency and real-time feeds. Data properties: irregular spacing, fat tails, volatility clustering, long memory.
- Strategies: market making (spread capture plus maker rebates under maker-taker pricing; inventory risk), statistical arbitrage (cross-venue or related securities), latency arbitrage (direct feeds versus the SIP/NBBO), news- and information-driven trading, momentum ignition (borderline). Illegal practices: front-running, spoofing, layering, wash trades; quote stuffing is abusive.
- Market structure since 2020: SEC proposals (tick sizes, order competition rule, Rule 605, best-execution rule), MiFID II, a consolidated tape, systematic internalizers, the rising importance of the closing auction, frequent batch auctions, Treasury electronification, 0DTE options, crypto perpetuals, FPGAs, deterministic matching engines, rising market-data fees, and the cloud for research but not low-latency execution.
- **Strategy lifecycle** (applies to any frequency):
  1. Idea: a testable inefficiency.
  2. Data and features, synchronized across venues.
  3. Realistic simulation that avoids lookahead and survivorship.
  4. Robustness checks: sensitivity, Monte Carlo, stress, out-of-sample.
  5. Optimization without overfitting: execution logic, sizing, inventory limits, kill switches.
  6. Paper or shadow trading, recording expected vs actual slippage, fill rate and latency.
  7. Code, security and operational-risk audits (memory leaks, race conditions, exposure caps).
  8. Go live with a tiny fraction of capital (about 0.1%), with failover, circuit breakers and DR.
  9. Ongoing maintenance; decay is expected.

### Ch2: Critical components
- **Requirements drivers:** asset class (number of symbols: US equities about 7k on 2 main venues vs FX about 100 pairs on hundreds of venues), horizon, and the number of users and strategies. More strategies means more pre-trade validation and compliance checks, which forces scalability.
- **Critical path:** Venues ⇄ **Gateways** (network connect, authenticate, subscribe; translate venue protocols such as FIX, binary or proprietary into internal structures; order acks; the *trading system* must time out unacknowledged orders and escalate to a human) → **Book Builder** (merges per-venue books into a consolidated, sorted book) → **Strategy** (split into a *signal* part and an *execution* part, where execution handles rejects, partial fills and retrying for equivalent liquidity) → **Order Manager / OMS** (collects orders from all strategies, tracks full lifecycle create/ack/fill/amend/cancel/reject, validates and pre-trade risk-checks before the venue, rejects internally so the strategy reacts faster) → Gateways.
- **Off critical path:** Command & Control (start/stop components, push parameters live), **Position server** (subscribed by OMS and strategies, enforces limits; e.g., a cap of $200k notional per asset rejects a further order), **Logging system** (central collection to file or DB), **Viewers** (read-only: positions, orders, trades, health), **Control viewers** (interactive), **News server**.
- **Order book design:** snapshot followed by incremental updates (never full-book resends). Operations: insert, amend, cancel and execute in O(1) or O(log n). Structure: a hash map from orderId to order metadata, with pointers to its price level and book, and a doubly linked list per level for time priority. Price levels sit in a vector searched linearly from the inside, which is cache-friendly and close to O(1) in practice. Best bid/ask lookup is constant time.
- **Transport:** TCP is ordered and reliable (orders); UDP is fast with no delivery guarantee (multicast market data). The medium matters: fiber, microwave (weather-sensitive), wire.
- **Isolation:** one process per strategy (crash containment, separate metrics), IPC or shared memory to a coordinator, preallocated memory. Containers suit research, backtesting, shadow trading and monitoring agents but add jitter on the hot path. Use canary or shadow rollouts and hot reloads.
- **Latency measurement:** stages are market data, decision, order handling and round trip. Instrument with high-resolution timers and in-memory telemetry, use hardware NIC timestamps and PTP/GPS clock sync, keep histograms with tail percentiles, put latency regression tests in CI, and send dashboards to Prometheus/Grafana or InfluxDB/TimescaleDB. Keep measurement consistent across sim, paper and live.

### Ch3: Exchange dynamics
- Exchange components: listings, matching engine, post-trade (clearing/settlement, now T+1), market data (sold, plus co-location), members (trading vs clearing, collateral), regulation and surveillance.
- Flow: order → per-symbol and per-price queues → the matching engine processes orders one at a time → book changes broadcast to all participants and trades sent to clearing. Binary protocols are used for speed; FIX is too slow for the microsecond tier.
- **Matching scenarios:** best price first (a buy at 100 fills against 99 before 100); partial fills leave the remainder resting; a non-marketable order rests; equal prices are broken by the algorithm.
- **Algorithms:** price-time FIFO (most common; amending price, and on some venues quantity, loses queue priority); pro-rata (allocation proportional to size); pro-rata with top-order (oldest filled first, then pro-rata); hybrids (CME mixes FIFO and pro-rata by product).
- **Venue adaptation:** IEX's 350µs speed bump blunts latency arbitrage; CME rewards speed and co-location at Aurora; Binance runs 24/7 with tiered and BNB fees, post-only flags and no co-location. Fees (maker-taker vs volume tiers) change which strategies make money. FIFO markets favor fewer cancel/replace cycles; pro-rata favors larger resting size. Backtest simulators must be exchange-specific (queue position, sequencing). Risk limits, throttles and order tagging differ per venue.

### Ch4: Hardware and OS
- Hardware is mostly off-the-shelf; configuration matters more. Topics: CPU cores, SMT/Hyper-Threading (adds jitter, often disabled), the L1/L2/L3 cache hierarchy and cache lines, NUMA (local vs remote memory; pin threads and the NIC to the same socket), PCIe devices tied to a NUMA node, and avoiding disk on the hot path.
- OS: kernel vs user space, system calls (vDSO for cheap time reads), context switches (expensive), preemptive vs cooperative scheduling, scheduler tuning (priority, affinity, real-time classes), interrupts (steer and limit them), huge pages to cut TLB misses, kernel-bypass networking (DPDK, Onload, VMA, RDMA, io_uring), Spectre/Meltdown mitigations that cost latency, SmartNICs/DPUs (BlueField; offload risk checks and timestamping; vendor lock-in), and compiler loop optimizations (a space/time tradeoff).

### Translating HFT architecture to a daily or intraday Python fund
| HFT component | Lower-frequency equivalent | Lesson |
|---|---|---|
| Market-data gateway | Vendor adapters (FMP/Norgate/OpenBB/IB historical) plus IB streaming adapter | One adapter per source that normalizes into a canonical schema; timeouts, retries, rate limits; never let vendor formats leak inward |
| Order gateway | IB `EClient`/`EWrapper` broker adapter | Single owner of the broker connection; ack/timeout handling; idempotent order IDs; reconnect logic |
| Book builder | Price/snapshot service plus bar store | Consolidated "current price" view used by sizing (`order_value` needs last price); snapshot plus incremental updates |
| Strategy = signal + execution | Factor/alpha model → target weights, and a separate execution policy | Signals produce *targets*; execution converts the delta into orders, handles rejects and partial fills, and picks order type (LMT vs MKT) |
| OMS | Order manager with lifecycle state machine | Track every order (new → submitted → partially filled → filled/cancelled/rejected); reject internally on limit breaches before reaching IB |
| Position server | Position/PnL service fed by `execDetails`/`updatePortfolio`, reconciled with broker | Pre-trade checks subscribe to it; reconcile internal vs broker positions every cycle |
| Command & control | CLI/config service, scheduler, kill switch | Start/stop/pause strategies, change parameters without redeploy |
| Viewers / logging | Dashboard (Dash/Streamlit/Grafana) plus structured logs plus alerts | Health, orders, fills, exposures, live vs backtest drift; alert on anomalies |
| Tick-to-trade latency | Signal-to-fill latency, data freshness, slippage vs arrival or close | Measure implementation shortfall as a distribution; regression-test it |
| Matching-engine knowledge | Auction (MOC/MOO) mechanics, queue priority for limit orders, fees | Know how your orders fill: closing auction for daily rebalance, limit orders lose priority on amend |
| Strategy process isolation | Separate processes or containers per strategy, distinct IB clientIds | One crash or bug must not take down others; per-strategy risk budgets |
| Canary/shadow rollout | Paper account → small live capital → scale | Run new versions in shadow and compare decisions before switching |

---

## 4. Components a hedge-fund system should have per these books

### 4.1 Modules and interfaces
1. **Data ingestion layer** (`ingest/`)
   - Vendor adapters for FMP bulk, Norgate, OpenBB providers, IB historical, FRED/ALFRED. Async downloader: semaphore, rate limiter, timeouts, per-symbol error isolation, incremental Parquet writer with a fixed schema.
   - Interface: `fetch(symbols, start, end) -> Arrow/Polars frame` in canonical columns (`date, symbol, open, high, low, close, adj_close, volume, source, ingested_at`).
   - Store raw close *and* adjusted close. Raw prices drive stops, limits and options; adjusted prices drive returns and performance comparisons. Never mix adjusted series from different vendors.
2. **Storage layer** (`store/`)
   - Raw lake: date-stamped, partitioned Parquet (by year and/or symbol) with a DuckDB/DuckLake catalog for SQL.
   - Research store: ArcticDB libraries (`prices`, `fundamentals/{year}`, `factors`, `signals`) with versioned writes, `append` for daily ingest, `update` for corrections, metadata (source, ingest date, notes), and `as_of` reads in backtests to stay point-in-time.
   - Entity master: security ID independent of ticker; lifecycle events (ticker change, delisting, M&A, spin-off); exchange calendar (exchange_calendars XNYS).
   - Live store: SQLite or Postgres for ticks, orders, fills and PnL snapshots (batch inserts).
3. **Data quality / cleaning** (`clean/`)
   - Lazy Polars pipeline: universe grammar filter, type casting, volume caps, null-OHLC drops, liquid/illiquid missing-data policy, outlier checks.
   - Validation report: gaps, zeros, negatives, split discontinuities, inception dates (the binding constraint), NaN counts.
   - Bias guards: survivorship (include delisted names), selection (rule-based universe chosen before looking at performance), backfill (series inception, index reformulations), lookahead (vintages/ALFRED, report-date lags for fundamentals).
4. **Factor / alpha library** (`factors/`)
   - Pure functions or Zipline CustomFactors: momentum 12-1 vol-scaled, short-term mean reversion z-score, Parkinson or low-vol, value/quality screens, PCA statistical factors, graph-centrality features.
   - Interface: `compute(panel, asof) -> Series[MultiIndex(date, asset)]`, using only data up to `asof`. Forward returns live in a separate evaluation module.
5. **Factor evaluation** (`research/eval_factor.py`)
   - Alphalens: IC by horizon (1/5/10/21/63), IC time series, quantile returns (monotonicity), top-minus-bottom spread, factor α/β, quantile turnover, rank autocorrelation. Group-neutral (sector) variants. Gates: mean IC around 0.05 or better with consistent sign, decay matched to rebalance frequency, turnover small enough to survive costs.
6. **Risk model / exposures** (`risk/`)
   - Rolling beta (130d default, compare 21/252), Fama-French regression and rolling exposures, MCAR, PCA exposures, correlation-network clusters, beta hedge sizing, CVaR/VaR, gross and net leverage, sector and concentration limits.
7. **Portfolio construction** (`portfolio/`)
   - Ranking to equal-weight long/short (1/(2N)), or an optimizer (CVXPY Mean-CVaR: Σw = 1, box constraints such as 0-10%, optional GPU solver at scale).
   - Output: a target-weights DataFrame (date × asset). This is the contract between research and execution, and it matches Hands-on's "strategy engine outputs weights".
8. **Backtesting** (`backtest/`)
   - Fast sweeps: VectorBT with fees, `rolling_split` walk-forward, and a one-sided t-test of OOS vs IS Sharpe to detect overfit.
   - Realistic runs: Zipline with schedule_function rebalances, PerShare commission, VolumeShareSlippage, `can_trade` and open-order checks, a benchmark, and an `analyze` hook.
   - The same factor code runs in both (Pipeline CustomFactor reused live in ch14).
9. **Strategy evaluation** (`research/eval_strategy.py`)
   - Pyfolio/empyrical: Sharpe, Sortino, Calmar, Omega, max DD and drawdown table, rolling Sharpe/vol/beta (66d), stress periods, exposures, holdings, sector allocation, turnover, slippage sensitivity, capacity sweep, round-trip stats, `live_start_date` for live-vs-backtest comparison.
10. **Execution / broker adapter** (`broker/ib/`)
    - `IBWrapper(EWrapper)`: callbacks into thread-safe stores (dicts plus `threading.Event` or queues): `nextValidId`, `orderStatus`, `openOrder`, `execDetails`, `updateAccountValue`, `updatePortfolio`, `pnl`, `historicalData`/`historicalDataEnd`, `tickPrice`, `tickByTickBidAsk`, `contractDetails`, `error`.
    - `IBClient(EClient)`: request wrappers returning DataFrames or values: `get_historical_data`, `get_market_data`, `get_streaming_data`, `get_account_values`, `get_positions`, `get_pnl`, `get_contract_details`, `send_order`.
    - Factories: `stock/future/option/combo_leg/spread(BAG)`; `market/limit/stop/trailing`.
    - Target API: `order_value`, `order_percent`, `order_target_quantity/value/percent`.
    - Replace fixed `sleep`s with end-callbacks and events plus timeouts; cancel snapshot requests; manage reqId pools.
11. **OMS + pre-trade risk** (`oms/`)
    - Order state machine; internal rejects (size, price band, notional per asset, gross/net limits, restricted list, short-borrow, duplicate detection); unacknowledged-order timeouts; kill switch (cancel all, flatten, disable strategy); throttles.
12. **Position & PnL service** (`positions/`)
    - Built from fills, reconciled against `updatePortfolio`/`reqPositions` each cycle. Poll `reqPnL` (≥3s) to build an intraday returns series, then compute real-time KPIs (CVaR $, DD, intraday vol and Sharpe computed by hand rather than with empyrical's daily annualization).
13. **Scheduler / orchestration** (`ops/`)
    - Calendar-aware jobs: post-close data ingest, then factor run, then target generation; pre-open checks; monthly or weekly rebalances; intraday loops (e.g., 60s). Hands-on uses PythonAnywhere plus Telegram or email notifications. Cookbook relies on manual runs.
14. **Monitoring / alerting / logging** (`monitor/`)
    - Structured logs from every component; dashboards (Dash/Streamlit/Grafana) for positions, orders, fills, exposures, PnL and live-vs-backtest drift; latency and slippage histograms; data-freshness checks; alerts (missed signal, NaN in inputs, rejected orders, limit breaches, disconnects).
15. **Research assistants (optional)** (`research/ai/`)
    - RAG over filings and agentic report generation, with structured outputs (Pydantic) and validation against known figures. Output stays out of the trading path without human review.

### 4.2 Data flow (daily/monthly equity long-short)
```
Vendors (FMP/Norgate/IB/FRED-ALFRED)
  -> async ingest -> raw Parquet lake (date-stamped, partitioned) + DuckDB/DuckLake catalog
  -> Polars clean/validate -> ArcticDB versioned research store (prices, fundamentals, metadata)
  -> factor library (as_of-safe) -> factor store (ArcticDB)
  -> [research] Alphalens eval -> VectorBT walk-forward -> Zipline realistic backtest -> Pyfolio eval -> approve
  -> [production, post-close] factor run for today -> portfolio construction -> target weights
  -> pre-trade risk / OMS -> IB adapter (order_target_percent per asset; LMT/MOC as policy)
  -> callbacks (orderStatus/execDetails) -> positions/PnL service -> reconciliation
  -> real-time KPIs + logs -> dashboards/alerts -> live-vs-backtest attribution -> research loop
```

### 4.3 Live deployment architecture
- **Processes:** (1) the broker gateway process owns the IB connection (one clientId), runs the EReader/`run` loop on its own thread, and publishes events (fills, status, account, ticks) to a queue or bus; (2) one strategy process per strategy (or a distinct clientId each, up to 32 per TWS/Gateway); (3) the OMS/risk service; (4) the position/PnL service; (5) the scheduler; (6) the monitor/dashboard. In-process threads are acceptable at first (the book's pattern: message loop thread plus PnL streaming thread plus main strategy loop), but thread-safe hand-off is required.
- **Environments:** paper account (port per TWS settings, Read-Only API until order code is trusted) → small live allocation → scale. Shadow-run new versions and diff their decisions before switching.
- **Safety:** localhost-only API, account specified explicitly, contract expiry roll logic, timeouts on every request, cancel-on-disconnect policy, a kill switch, and a daily broker-vs-internal reconciliation.
- **Ops gaps the books leave open:** IB Gateway headless/auto-login (IBC), reconnect and backoff, nightly TWS restarts, a structured logging framework, persistent order journals, secrets management beyond `.env`, and CI tests (including a latency/slippage regression analogous to HFT CI).

---

## 5. Top 15 principles

1. **Point-in-time or nothing.** Version every dataset (ArcticDB `as_of`), store vintages for revised data (ALFRED), lag fundamentals to report dates, and include delisted names. Lookahead is the "cardinal sin". Treat `.shift(-1)` as evaluation-only.
2. **Separate signal from execution.** Alpha models emit target weights. Execution converts the delta to orders and handles rejects and partial fills. The target-percent API is the stable interface between backtest and live.
3. **Evaluate the factor before the strategy.** Check IC by horizon, decay, quantile monotonicity, spread, turnover and rank autocorrelation. Only signals that pass go to portfolio backtests. IC around 0.05 is good, and a statistically significant IC can still be economically trivial.
4. **Walk-forward or it didn't happen.** Use time-ordered splits, optimize in-sample, test out-of-sample, and test statistically whether OOS holds up. Expect degradation; if OOS collapses, the strategy was overfit.
5. **Model costs and capacity explicitly.** Commission, volume-share slippage, turnover, slippage sensitivity and capacity sweeps. High-turnover factors must earn their costs.
6. **Use a composite risk view.** Sharpe alone misleads. Add Sortino, Calmar, Omega, CVaR, max DD and duration, rolling metrics, stress windows, leverage, exposures and concentration.
7. **Know your exposures and hedge the ones you don't want.** Rolling beta, Fama-French or PCA exposures, MCAR. Beta-hedge to isolate alpha, and watch how exposures drift by regime.
8. **The OMS is the first line of defense.** Every order goes through internal validation (size, price, notional, gross/net, restricted lists) and a state machine. Reject internally, time out unacknowledged orders, keep a kill switch.
9. **The broker owns the truth; reconcile.** Build positions from fills but reconcile against broker positions and account values every cycle. Never size off stale state.
10. **Asynchronous by design, with events instead of sleeps.** IB is request→callback. Run the message loop on its own thread and synchronize with end-callbacks and events plus timeouts. The book's fixed sleeps are a known weakness.
11. **Isolate strategies.** Separate processes or clientIds and per-strategy risk budgets, so one bug cannot sink the book. Roll out through paper → shadow → tiny capital → scale.
12. **Measure the live implementation and explain the drift.** Stream PnL into returns, compute real-time KPIs and track slippage against the decision price as a distribution. Most professional time goes to explaining live-versus-backtest differences.
13. **Know the venue.** Matching rules (FIFO vs pro-rata), loss of priority on amends, auctions, fees and order types differ by venue. Design execution around them, for example the closing auction for daily rebalances and limit orders for options and illiquid names.
14. **Data plumbing matters as much as models.** Use columnar storage (Parquet), lazy and streaming engines (Polars/DuckDB), async rate-limited ingest, fixed schemas, raw and adjusted prices side by side, and a validation report on every load. Reach for GPU or parallelism only when benchmarks justify it.
15. **Understand how a strategy behaves and treat it as part of the portfolio.** Know the downside profile and the regimes it needs (at least one full cycle), avoid mental accounting, and keep code small, typed and testable (functions, no global parameters, docstrings). Verify AI-generated code and research. Automation amplifies both discipline and mistakes.
