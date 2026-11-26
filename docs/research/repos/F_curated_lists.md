# F. Curated lists: awesome-quant, awesome-systematic-trading, awesome-fintech, EliteQuant, Quant-Developers-Resources

Scope of this note. These five repositories are link lists, not codebases, so there is no architecture to dissect. I mined them for (a) the open-source libraries, datasets and strategy families that bear on the gaps in `quantfund`, and (b) the process ideas that the newest entries encode. Method: read-only (grep/sed) over the shallow clones. No code was executed or imported.

Three caveats apply to everything below.

1. **Maintenance status could not be verified.** I had no network access. Where I say "maintained", I mean only that the list says so (awesome-quant marks some entries "Last updated: ..." or moves them to a "Historical & Archived" section; `docs/choosing-backtesting.md` states its linked projects were checked on 2026-11-14). Star counts in awesome-systematic-trading are dynamic badge images, so no numbers survive in the clone. Treat every "well maintained" below as a prior, to be checked with `pip index`, release dates and open-issue counts before any dependency is added.
2. **Licences are mostly not stated in the lists.** Licence remarks below come from my own background knowledge of well-known projects and are flagged "(verify)". They are not evidence from the repos. Only a few entries state a licence themselves (for example one entry says "MIT-licensed").
3. **Much of awesome-quant's recent growth is promotional.** A large share of the entries from 2025-26 (the "MCP", "agent", "AI trading OS", "70.9% walk-forward validated accuracy" kind) are one-person projects with marketing descriptions. They are useful as a catalogue of *ideas the community thinks matter* (look-ahead gates, hash-chained audit logs, fail-closed pre-trade checks), not as dependencies.

Files read: `awesome-quant/README.md` (about 158 KB), `awesome-quant/docs/choosing-backtesting.md`, `awesome-quant/AGENTS.md`, `awesome-systematic-trading/README.md`, `awesome-fintech/README.md`, `EliteQuant/README.md`, `Quant-Developers-Resources/README.md` plus its `Risk Management`, `Projects` and `Artificial Intelligence/AI Agents` folders. Clone note: the strategy implementation files referenced by awesome-systematic-trading (`static/strategies/*.py`) are present only as links in the table; I did not read them, and the strategy list itself says the table has moved to an external commercial site.

---

## 1. Group summary table

| Repo | What it is | Quality (1-5) | Verdict | Best idea in one line |
|---|---|---|---|---|
| awesome-quant | Large categorised list (about 20 sections) of quant libraries, data sources, backtesters, risk tools; recently inflated with many new low-visibility entries | 3 for the stable core, 2 for the new tail | Reference only (mine for libraries) | Its `docs/choosing-backtesting.md` validation checklist: pick the simulator whose data model and fill rules you can explain; look-ahead, survivorship, costs, holdout, reproducibility |
| awesome-systematic-trading | 97 libraries plus a 40+ row table of academic strategies with Sharpe, vol and rebalance frequency | 3 (strategy table), 2 (libraries: old, many dead) | Reference only | A taxonomy of published anomalies with rebalance frequency, useful as a replication backlog (but see the selection-bias warning in section 3.2) |
| awesome-fintech | Short list about payments, banking, compliance; 4-5 finance-data entries | 1 for us | Skip | EDGAR Tools and FRED/ALFRED client are the only relevant lines |
| EliteQuant | Older (about 2018-19) list of platforms, IB wrappers, data vendors, a long tail of RL/LSTM repos | 2 | Skip (stale) | Vendor name list (OneTick, AlgoSeek, IQFeed, Intrinio, EOD, Quandl) as a data-shopping checklist |
| Quant-Developers-Resources | Interview-prep and learning roadmap (topics, books, PDFs, 8 empty-ish "projects") | 1 for us | Skip | The risk-management topic roadmap is a mildly useful checklist (Almgren-Chriss, stress tests, EWMA/GARCH) |

---

## 2. Per-repo notes

### 2.1 awesome-quant (the only repo here that matters)

**Purpose and structure.** `README.md` is the source of truth; `parse.py` and `site/generate.py` build a static website and enrich entries with GitHub, CRAN and PyPI metadata (`AGENTS.md`). Entries carry inline backtick tags (`Python`, `MCP`, `Data`, `Rust`). Sections of interest to us: Trading & Backtesting (line ~183), Portfolio Optimization & Risk Analysis (~356, which in this version also swallows validation tooling), Factor Analysis (~407), Market Data & Data Sources (~465), Calendars (~608), Commercial & Proprietary Services (~744), Historical & Archived Projects (~830).

**Best ideas (with evidence).**

- *A validation-first guide to choosing a backtester* (`docs/choosing-backtesting.md`). It explicitly says popularity does not tell you which assumptions fit, and gives a six-point checklist (look-ahead, survivorship, costs and fills, portfolio rules, out-of-sample discipline, reproducibility). Our `docs/04_validation_protocol.md` already covers all six; the useful part is the sentence "a configurable cost field is not evidence that its value is realistic", which argues for calibrating our sqrt-impact parameters against realised paper/live slippage rather than leaving defaults.
- *The cluster of small "audit" tools that appeared recently* (section "Portfolio Optimization & Risk Analysis" and "Trading & Backtesting"): `lookahead-free`, `pit-release-gate`, `backtest-audit-kit`, `Backtest Integrity Guard`, `rulelint`, `backtest-bias`, `edgar-traps`, `canli-backtest`, `canli-pit-lake`, `pit-adjuster`, `ashare-data-immunity`, `factor-qc`, `Perception-XAlpha Lite`, `purgedcv`, `TokIO`, `falsification-ledger`, `autonomous-audit`, `Evidence Deflator`, `TraderHarness`. The one-line descriptions show what practitioners now consider the *failure modes worth automating*:
  - incomplete cross-section at signal time because data arrive staggered (`pit-release-gate`);
  - Form 4 filings about a different issuer, 13F-NT counted as a position (`edgar-traps`);
  - decide at close, fill at next open, and raise on violation (`canli-backtest`; this is exactly our backtester's rule);
  - every market-data read takes an explicit as-of, and corporate actions filter on when they became *known* (`canli-pit-lake`, a DuckDB/Parquet design, i.e. the same stack as ours);
  - hash-chained pre-registration of "what evidence would kill this" (`falsification-ledger`) and tamper-evident SHA-256 chains for agent decisions (`autonomous-audit`);
  - how much of an LLM trading backtest lies before the model's training cutoff (`Evidence Deflator`), plus entity/date masking for LLM backtests (`TraderHarness`).
  I could not read their code, so I cannot say how well they do it. As concepts they are sound and cheap.
- *Fail-closed, deterministic pre-trade gates for agents*: `Deadlatch` ("12 deterministic fail-closed rules and a local audit log"), `midas-core` (LLM agents author orders, a separate broker process enforces fifteen fill-time rules). This matches our `signals.agent_gate` and `execution.pretrade` design and supports the decision to keep LLMs outside the order path.
- *A pointer set of mature libraries* (section 3 below).

**Red flags.**

- Many new entries make performance claims in their own description ("70.9% walk-forward validated accuracy" for a crypto bot, "9 ML models ranked by Sharpe", "autonomous multi-agent quantitative hedge fund"). Accuracy figures without cost-aware P&L are not evidence of anything. We should ignore them.
- Hosted/commercial entries are mixed into the data section (Commercial & Proprietary Services). Free tiers can disappear; none should sit on our critical path.
- Several "MCP server" entries wrap scraped or unofficial endpoints. For an agent layer, each third-party server is an injection and supply-chain surface.
- Dead or archived projects remain visible (pyfolio, empyrical, alphalens, zipline original, `yahoo-finance`, `chinesestockapi` marked "Last updated: 2015"). The list does point to the "-reloaded" forks, which is the right signal.
- The list has no quality bar for licences or maintenance; ordering within a section is not by quality.

### 2.2 awesome-systematic-trading

**Purpose.** A list of 97 libraries and 40+ academic strategies (README header counts), plus 55 books, 23 videos, blogs and courses. The strategy table has moved to an external site ("Strategies are now hosted here"), and the page carries a promotional banner for that commercial site; the clone still holds the old table.

**Libraries.** Event-driven (vnpy, zipline, backtrader, QUANTAXIS, Lean, rqalpha, nautilus_trader, HFTBacktest, aat, lumibot), vectorised (vectorbt, pysystemtrade, bt), crypto (freqtrade, jesse, OctoBot, hummingbot), brokers (ccxt, ib_insync), data (OpenBB, yfinance, AkShare, pandas-datareader, findatapy, cryptofeed, Crypto Lake), optimisation (PyPortfolioOpt, Riskfolio-Lib, Deepdow), pricing (FinancePy, PyQL, tf-quant-finance), databases (ArcticDB, Marketstore), ML (Qlib, FinRL, MlFinLab). The library part is a subset of awesome-quant, older and less curated. I treat it as corroboration: where both lists name a library, the signal that it is "known" is stronger.

**Strategy table (the unique content).** Each row has Sharpe, volatility, rebalancing frequency and a QuantConnect implementation. The table is "ordered by descending Sharpe ratio", and the Sharpes are QuantConnect backtests of each paper's rule. Critical reading:

- Sorting by backtested Sharpe is selection on the outcome. The top rows (Asset Growth 0.835, Short-Term Reversal 0.816, Earnings-Announcement Reversal 0.785) are the winners of about 40 draws and will regress.
- The same table shows the opposite effect: the plain "Momentum Factor Effect in Stocks" has Sharpe -0.008 and "Accrual Anomaly" -0.272. That is an honest reminder that a published anomaly implemented naively on a given universe/period can have no edge, which is exactly what McLean and Pontiff (2016) found after publication (decay of roughly a half in out-of-sample plus post-publication returns; verify figure).
- No costs or capacity are listed. Weekly and daily rows (reversal, pairs) are precisely the ones where costs matter most.
- Volatilities are 4-25% with no indication of leverage; some rows are single-instrument or index-level (turn of the month, payday, January barometer), irrelevant to a cross-sectional book.

**Red flags.** Stars are badge images (unreadable offline); "Some of them are old and not maintained" is stated for the bots section; several strategies are small-sample curiosities (soccer clubs' stocks, payday anomaly, January barometer).

### 2.3 awesome-fintech

Payments, banking, compliance, UI components. Only the "Financial Data & APIs" block matters: EDGAR Tools (13F, 8-K, fundamentals, insider transactions), a FRED/ALFRED client, TuShare. Nothing else. Skip.

### 2.4 EliteQuant

Apache-2.0 licensed list (LICENSE file present) of platforms, trading systems (MetaTrader, NinjaTrader, StockSharp, vnpy, IBridgePy, ib_insync, qtpylib), quantitative libraries, a very long tail of deep-learning and RL "stock prediction" repos, data vendors (Quandl, iex, OneTick, IQFeed, QuantQuote, AlgoSeek, EOD, Intrinio, Arctic, SEC EDGAR API), crypto, companies, forums. It dates from the IB-via-IbPy era. The "Quantitative Model" section is the weakest in the group: dozens of LSTM/RL price-prediction repos, all categories our own research synthesis deliberately excluded (`docs/03_research_synthesis.md` section 3.4). The only reusable content is the vendor list for intraday and tick data. Skip.

### 2.5 Quant-Developers-Resources

An interview-preparation repo: hiring process stages, topic lists, books (PDFs for Python, C++, mathematics), resume templates, FPGA/CUDA/OS folders. `Projects/` has eight stubs (cointegration pairs, ARIMA+GARCH, Bollinger bands, LSTM forecasting) whose readmes are essentially empty (the cointegration readme is a single heading). `Risk Management/README.md` is a topic checklist (VaR/ES, GARCH/EWMA, Almgren-Chriss, stress testing). `Artificial Intelligence/AI Agents/README.md` is a topic list (ReAct, tool use, LangGraph, CrewAI). No code, no data, no schema. Skip.

---

## 3. Mining the lists for our gaps

### 3.1 Library shortlist by gap

Format: the library, what it would replace or add, licence (from memory, verify), and a depend / implement / reference verdict reasoned from correctness risk, maintenance risk and lock-in. "Pin" means a version pin plus a golden-test file in our suite.

**General decision rule used.** Depend when (a) the problem is numerically hard or protocol-heavy, (b) our own implementation would take weeks and carry subtle bugs, (c) the library sits behind an interface we own so replacement is a day's work, and (d) the licence does not infect our code. Implement ourselves when the core is small (a few hundred lines), correctness is cheap to test against analytic cases, and *the exact definition matters for point-in-time correctness* (most of our research infrastructure). Use as test oracle when a heavy library is the ground truth but we do not want it in production.

#### Gap 1: real data vendors and point-in-time fundamentals

| Library (as listed) | Adds / replaces | Licence (verify) | Verdict |
|---|---|---|---|
| **edgartools** (awesome-quant "AI-native SEC EDGAR library with XBRL financials ... 17+ typed forms"; awesome-fintech "EDGAR Tools") | Free fundamentals from XBRL with *filing dates*, Form 4, 13F, 8-K. Fills the missing PIT fundamentals layer. | MIT, I believe | **Depend**, behind a `FundamentalsSource` interface. Its filing-date semantics are the thing we need; but XBRL tag mapping across companies is messy, so we own the normalisation and the `available_at` rule, and keep raw filings cached. |
| **pystlouisfed / fedfred / FRB** (ALFRED vintages) | Macro series with vintage (as-first-published) data, needed to avoid revised-data look-ahead in regime/macro features | MIT-style | **Depend** (thin HTTP clients, low lock-in); store vintages in our versioned Parquet. |
| **yfinance** | Free daily prices | Apache-2.0 but scrapes an unofficial endpoint and has terms-of-service risk | **Keep for dev only.** Adjusted close is revised silently, delisted names are absent (survivorship). Never feed a live decision or a validation result from it. |
| **tiingo** (python client; listed) | Cheap, documented daily prices with splits and dividends separate | Client MIT | **Depend as first real vendor** behind our `DataSource`, after comparing against a second source. |
| **OpenBB** (platform with provider integrations) | One interface to many providers | AGPL-3.0, I believe | **Reference only / do not link.** Copyleft network clause and a large dependency tree are a bad fit for a closed fund codebase; also wraps the same vendors we can call directly. |
| **findatapy / pandas-datareader** | Generic download wrappers (Bloomberg, Quandl, FRED, Fama-French) | Apache / BSD | **Reference.** pandas-datareader is useful for Fama-French factor returns used as test factors in our factor risk model (see gap 2). |
| **exchange_calendars / pandas_market_calendars / market-prices** | Trading calendars, early closes, holidays | Apache-2.0 / MIT | **Depend** on exchange_calendars (it is the one zipline-reloaded uses). Calendar bugs are silent and costly; do not hand-roll. |
| Vendors named in EliteQuant/awesome-quant (Norgate-class survivorship-free data, Sharadar-class fundamentals, Tradevo "point-in-time US equity fundamentals from EDGAR with filing dates and restatements", Massive/Polygon-class free tier) | Survivorship-free prices and restated fundamentals | commercial | **Buy, don't build**, for prices; for fundamentals, EDGAR via edgartools is the zero-cost start. The lists give names but nothing on quality. Run a vendor bake-off with our own data validator (SPEC-01) before choosing. |

Design point from first principles: the dominant error in equity research is not the model but *what was knowable when*. Fundamentals need three timestamps (period end, first-filed/acceptance time, restatement vintages), prices need split/dividend-factor histories that were known on the day, and universes need delisted names. `canli-pit-lake` describes the same design (explicit as-of on every read), so it is a corroboration, not a dependency.

#### Gap 2: factor risk model

The lists do **not** point to any open Barra-style implementation (none of the Python entries is one). What they offer:

| Library | Relevance | Licence (verify) | Verdict |
|---|---|---|---|
| **Riskfolio-Lib** | Factor-model regressions (stepwise, PCA), risk contributions, HRP/NCO, CVaR; broad | BSD-3 | **Reference and test oracle.** Do not depend in the core path. |
| **skfolio** | scikit-learn-style portfolio models, factor model, Black-Litterman, preselection, cross-validation for portfolios (including combinatorial purged) | BSD-3 | **Optional adapter / oracle.** Good API; use to cross-check our HRP/ERC/MVO-LW outputs in golden tests. |
| **factorlasso** | Sparse factor loadings with sign constraints, group-LASSO | unknown | **Reference only** (small, new project). |
| **alphalens-reloaded** | Factor tear sheets (IC, quantile returns, turnover) | Apache-2.0 | **Reference.** We already implement `research.ic.quantile_returns/turnover`. |
| **Qlib** (Microsoft) | Alpha158 features, data layer, model zoo, workflow | MIT | **Reference** for feature catalogue (Alpha158 is a useful checklist of causal features). Do not adopt its data layer or workflow (it would replace our PIT contract). |
| **toraniko** (cloned in another group, not in these lists) | Cross-sectional factor model | - | See the other group's report. |

Verdict: **implement ourselves.** A daily cross-sectional factor risk model is small: per-day weighted least squares of returns on (industry dummies, beta, size, momentum, value, vol, ...), a factor-return covariance with shrinkage and EWMA half-life, and a specific-risk model. The error risk is in conventions (cap-weighted WLS, winsorising, standardising within date, sector-constrained size), and those are *our* choices which must be pinned and tested. Use Riskfolio/skfolio only as an independent check of risk decomposition on synthetic data where the true loadings are known. We already have a synthetic data generator, so we can plant factor structure and test that the model recovers it.

#### Gap 3: broker adapters

| Library | Role | Licence (verify) | Verdict |
|---|---|---|---|
| **ib_insync / ib_async** (awesome-systematic-trading lists `ib_insync`; awesome-quant's `ibkr-httpapi` uses `ib_async`, the community continuation after the original author stopped) | IBKR TWS/Gateway client with sync/async API | BSD-2 | **Depend**, behind our `Broker` protocol. Hand-writing the IB wire protocol is wasted effort and error-prone. Prefer `ib_async` if confirmed maintained. Lock-in is low because we keep our own order model. |
| **ccxt** | Unified REST/WebSocket API for 100+ crypto exchanges (and some derivatives) | MIT | **Depend** if/when crypto is in scope; use only for order routing and market data, never for its "unified" position or margin semantics, which differ between venues. |
| **alpaca** (named in several entries such as TradeSight; the SDK itself is not listed) | US equities/ETFs paper and live, simple REST | Apache-2.0 | **Best first live adapter for a daily equity fund** (commission-free, fractional, paper account). Not in the lists as a library; note it as outside evidence. |
| **pylivetrader / qtpylib / IBridgePy / lumibot / StrateQueue** | Frameworks that fuse strategy and broker | various | **Skip.** They couple strategy to broker; our design deliberately separates them (target weights are the only contract). |
| **QuantConnect Lean, nautilus_trader** | Full engines with many broker connectors | Apache-2.0 / LGPL-3.0 | **Reference.** Their adapter *patterns* (client order id, reconciliation, rate limiting) are worth studying; adopting the engine replaces our OMS. |

Principle: the adapter's hard part is not API calls; it is **idempotent order IDs, startup reconciliation of positions and open orders, partial-fill handling and what to do when the connection drops mid-submission**. These are exactly the properties our OMS state machine and kill switch encode. Evidence in the lists: `midas-core` and `Deadlatch` frame it as "fail-closed, enforced by a separate process".

#### Gap 4: experiment tracking

The lists contain **nothing credible** for this gap (no MLflow, W&B, DVC or Sacred entry in any of the five). The nearest items are `falsification-ledger` (hash-chained pre-registration), `SmartMoney-Cub` and `SHORTLIST` ("freezes point-in-time run envelopes and evidence"), `LR-AutoInvest` ("idempotent CSV updates, price-history revision checks") and `AgentQuant` (SQLite memory of trials with holdout evaluation). Verdict: **implement ourselves** on top of the existing ledger (it already counts trials for DSR). Add a run manifest (config hash, data snapshot hash, git SHA, lockfile hash, random seeds, code-version of the allocator) and make every ledger row reference it. If a UI becomes necessary, MLflow (Apache-2.0, from my own knowledge, not these lists) can *read* our manifests; do not make it the source of truth because trial counting for multiple-testing correction must live in our own audited store.

#### Gap 5: monitoring dashboards

Only `yliveticker` ("Docker Compose Grafana dashboard"), `etfray` (terminal ETF analytics), `fincore`, `quantstats`, `pyfolio-reloaded`, `empyrical-reloaded` and `jquantstats` (performance tear sheets) appear. None monitors a live system. Verdict: **implement the metrics ourselves** (a small module emitting JSONL / Prometheus text format), and visualise with whatever is convenient (Grafana or a Streamlit page) later. `quantstats` (Apache-2.0, I believe) is fine as an optional report generator, but our own `research.stats` is the source of truth for PSR/DSR. Live-ops metrics worth tracking are in proposal 9.

#### Gap 6: futures and crypto

| Library | Role | Licence (verify) | Verdict |
|---|---|---|---|
| **pysystemtrade** (Rob Carver) | Reference implementation of volatility-targeted trend/carry on futures: forecast scaling, instrument diversification multiplier, position inertia, roll handling | GPL-3.0 | **Reference only** (copyleft). Reimplement the ideas: a forecast is scaled to a fixed absolute-value target, combined with a diversification multiplier derived from correlation, positions are buffered to cut turnover. Cross-check with `TrendFollowingSystems` (closed-form Sharpe/skew of trend systems). |
| **PyTrendFollow** | Futures trend following | unknown, old | Skip. |
| **ccxt** + **cryptofeed** (WebSocket feed handler) + **tardis-python / Crypto Lake** (commercial HF crypto data) + **pricehub** + **perp-funding-collector** | Crypto data and order access; funding-rate collection | MIT / XFree86-style / commercial | **ccxt: depend. cryptofeed: depend only if we go live-streaming. Tardis: buy if needed. Others: reference.** |
| **freqtrade, jesse, OctoBot, hummingbot** | Complete crypto bots | GPL-3.0 (freqtrade) / others | **Skip** (whole-system, copyleft, strategy and execution fused). |
| **commitments-of-traders** (CFTC client) | COT positioning, a public dataset | - | Reference; could be a free futures signal later. |

First-principles note: futures and crypto are not "more equities". They add instrument metadata (multiplier, tick size, expiry, margin), roll rules and continuous-contract construction (back-adjustment is a PIT problem too), funding rates for perpetuals (a carry cost and a signal), 24/7 sessions (our daily "next-open" fill rule needs redefining), and counterparty/venue risk. This is a schema extension plus new calendars, not a library import.

#### Gap 7: intraday

| Library | Role | Licence (verify) | Verdict |
|---|---|---|---|
| **hftbacktest** | Tick-level backtester with limit-order queue position and latency models, Numba | MIT | **Reference** for queue/latency modelling; only relevant if we ever market-make or schedule execution. |
| **nautilus_trader** (Python+Rust) | Event-driven engine, backtest/live parity | LGPL-3.0 | **Reference.** Adoption would replace our backtester and OMS. |
| **ArcticDB** | Tick/time-series store (Man Group) | BSL (source-available), I believe | Our DuckDB/Parquet design is enough for daily; revisit for tick data and check the licence. |

Verdict: **defer.** For a daily cross-sectional fund, intraday data matters only for (a) better execution (auction/VWAP slicing) and (b) realistic next-open fill modelling. Our sqrt-impact model already covers (b) at first order. Do not take a dependency until we have an execution-cost shortfall measured from live fills that justifies it.

#### Gap 8: portfolio optimisation

| Library | Role | Licence (verify) | Verdict |
|---|---|---|---|
| **cvxpy** (listed in awesome-systematic-trading "Data Science") | Convex modelling language; QP/SOCP with OSQP/Clarabel/ECOS solvers | Apache-2.0 | **Depend.** Constrained mean-variance with turnover, sector, beta and factor-exposure constraints is a convex QP; hand-written solvers are a classic source of infeasibility and edge-case bugs. We keep our own Ledoit-Wolf covariance and cost model and pass the arrays in. Lock-in is nil. |
| **skfolio** | Portfolio models, nested-cluster optimisation, CVaR, cross-validated model selection | BSD-3 | **Optional oracle / adapter.** |
| **Riskfolio-Lib** | Many risk measures (CVaR, EVaR, tail, drawdown), HRP/HERC/NCO, constraints | BSD-3 | **Oracle for golden tests.** |
| **fortitudo.tech** | CVaR optimisation and entropy pooling (Bayesian views for stress tests) | unknown | Reference; entropy pooling is a clean way to express scenario views. |
| **mlfinlab** (Lopez de Prado implementations) | Triple barrier, CPCV, HRP, bet sizing | Became a commercial/closed product (from my own knowledge; verify) | **Do not depend.** Use as pointer to the book algorithms we already implement. |

Principle: optimisation does not rescue a weak signal (our own synthesis says so). The value of the optimiser is *constraint handling and cost-awareness*, which is where a convex solver wins. Keep inverse-vol as default; use cvxpy for the constrained, cost-aware variant and log it as a trial.

#### Gap 9: options and vol surfaces

| Library | Role | Licence (verify) | Verdict |
|---|---|---|---|
| **py_vollib / vollib** | Fast BSM/Black/Bachelier prices, IV, Greeks (Peter Jaeckel's "Let's Be Rational" IV solver is the core) | MIT | **Test oracle** for our BSM/IV (we already have golden vectors from the book); optional fast IV path. |
| **QuantLib via PyQL / quantra** | Full-featured pricing and curve building | BSD (QuantLib) | **Test oracle only.** Heavy build, awkward API; a poor runtime dependency for a Python-first codebase. |
| **FinancePy** | Pure-Python derivatives pricing incl. equity, rates, FX | GPL-3.0 | **Reference only** (copyleft). |
| **pysabr, StochVolModels, stochastic-rs, fypy, Pyderivatives** | SABR, Heston-family calibration, risk-neutral densities, IV surfaces | various, small | **Reference.** SVI is not named in the list but is the standard arbitrage-aware smile parametrisation; implement it (about 150 lines plus a no-butterfly/no-calendar-arbitrage check) and test it against synthetic Heston surfaces. |
| **arch** (listed in several) | GARCH/EGARCH volatility forecasting | NCSA (BSD-like) | **Depend**, optionally, for volatility forecasts; our features have simpler estimators, and GARCH is useful mostly for options. |
| **optionlab, vanna, flashalpha-fill-simulator** | Strategy payoff evaluation, Greek-attributed P&L, option fill models | various | Reference. Greek-attributed P&L (decompose each trade into delta, gamma, vega, theta) is a good validation idea for any options book. |

#### Gap 10: agent tooling

The lists show a flood of "TradingAgents-style" frameworks (TradingAgents, AI Quant Agents, VerumTrade, Nova-TradingAgent, Lumina Capital, Vibe-Trading, QuantDinger, PRISM-INSIGHT, ...), MCP servers (financekit-mcp, tradingview-mcp, filingrail-mcp, edgar-mcp style), and skill libraries (Alpha Skills, Algo-Trading-Skills with 501 skills). Verdict:

- **Do not depend** on any of these frameworks. Multi-agent "debate" pipelines are unevaluated; nothing in the lists shows holdout evidence net of costs.
- **Depend on** the official `mcp` Python SDK only, if we expose our own *read-only* MCP server (ledger queries, IC reports, forensics, data-quality reports). That keeps agent tooling inside our permission boundary.
- **Borrow design**: (a) deterministic, fail-closed pre-trade gates owned by a separate component (`Deadlatch`, `midas-core`); (b) hash-chained decision logs (`autonomous-audit`); (c) pre-registered thesis that fails when numbers lack citations (`thesis-ci`); (d) LLM contamination controls (`Evidence Deflator`, `TraderHarness`): an LLM-derived signal is only evaluable on dates after the model's training cutoff, or with entity and date masking; otherwise the backtest can be memory, not forecast.
- `AutoHypothesis`, `AgentQuant`, `AlphaFinch`, `QuantGPT`: LLM-proposed strategies judged on a sealed holdout. A sound pattern *if* the holdout is truly sealed and trial counts feed DSR; otherwise it is an automated p-hacking engine. Our ledger-based trial counting already solves the accounting half.

### 3.2 Strategy families from awesome-systematic-trading, ranked for a daily cross-sectional equity fund

Ranking criteria, in order: (1) a documented economic mechanism (risk premium, behavioural bias, or constraint/friction) that explains *why* the return persists, (2) published evidence out of sample or across markets, (3) survivability after costs at daily/weekly rebalance, (4) data availability at our tier (needs PIT fundamentals? needs event calendars?), (5) correlation with what we already cover (momentum, reversal, vol features exist). Paper citations are from my own knowledge, not the repo (the repo gives only titles and a source link); verify before relying. "Net" means after plausible costs, which none of the list's Sharpes include.

| Rank | Family (list titles) | Economic mechanism | Published evidence | Concerns for us | Data needs |
|---|---|---|---|---|---|
| 1 | **Low volatility / betting against beta** (Low Volatility Factor Effect; BAB in stocks, listed Sharpe 0.717 and 0.594) | Leverage-constrained and lottery-seeking investors overpay for high-beta/high-vol stocks; flat or inverted risk-return line (Frazzini-Pedersen 2014; Ang et al. 2006 on idiosyncratic vol) | Long, international, robust across sub-periods | Long-short must be beta-neutral or it is just a short-equity-beta bet; crowded; time-varying; our vol-target overlay must not double-count | Prices only; easiest |
| 2 | **Profitability / quality** (ROA Effect; FSCORE combos) | Gross profitability predicts returns beyond value (Novy-Marx 2013); Fama-French RMW; Piotroski 2000 for FSCORE | Strong, multiple markets, less turnover | Needs PIT fundamentals (gap 1); definitions vary (GP/A vs ROA); the list's ROA row has only Sharpe 0.155, a reminder that implementation matters | PIT fundamentals |
| 3 | **Investment / asset growth** (Asset Growth Effect, listed 0.835) | Firms that expand assets quickly have overinvested/over-valued; Cooper-Gulen-Schill 2008; Fama-French CMA | Strong, long-lived | Yearly rebalance means very few independent bets per year; heavily selected by Sharpe ordering | PIT fundamentals |
| 4 | **Residual (idiosyncratic) momentum and 12-1 momentum** (Residual Momentum Factor; Momentum Factor Effect; 52-weeks high) | Underreaction and slow information diffusion; residual momentum removes the market/factor component that drives crashes (Blitz et al. 2011); 52-week-high anchoring (George-Hwang 2004) | Very strong long-run evidence, but momentum crashes (Daniel-Moskowitz 2016) | The list's plain-momentum row has Sharpe -0.008 and residual momentum 0.24: implementation and period sensitivity are real. Needs a factor risk model (gap 2) to residualise; combine with vol-scaling | Prices; factor model for residuals |
| 5 | **Short-term reversal** (Short Term Reversal in Stocks, 0.816; Reversal During Earnings Announcements, 0.785) | Liquidity provision: price pressure from order imbalance reverts (Jegadeesh 1990; Lehmann 1990); earnings-day reversal separates information from pressure | Strong gross, but concentrated in small/illiquid stocks and in high-turnover trading | **Costs dominate.** Weekly/daily turnover with our sqrt-impact model will eat much of the edge; must be liquidity-filtered and volume-conditioned; interacts with our fwd-open fill assumption (bid-ask bounce inflates measured reversal when entry uses close prices) | Prices, volume; earnings dates PIT for the variant |
| 6 | **Earnings-announcement effects: PEAD and the announcement premium** (Earnings Announcement Premium 0.192; related rows) | Post-earnings-announcement drift: underreaction to earnings surprise (Bernard-Thomas 1989); announcement-month premium compensates for information risk or attention (Frazzini-Lamont) | PEAD is well documented but has weakened in liquid US large caps | Needs an *as-reported* earnings calendar and consensus (SUE needs estimates or a seasonal random-walk proxy); event-time labels | Earnings dates, estimates or SUE proxy |
| 7 | **Value (book-to-market, CAPE-like)** (Value Factor B/M, 0.526) | Distress risk and/or extrapolation errors (Fama-French 1992; Lakonishok et al. 1994) | Strong long run, weak in the last decade in US | Poor standalone Sharpe, but diversifying versus momentum (negative correlation); needs clean book equity | PIT fundamentals |
| 8 | **Short interest** (Short Interest Effect, 0.079 in the list) | Informed shorting predicts underperformance (Dechow et al. 2001) | Moderate; weaker after 2000s | Data are semi-monthly with publication lag (PIT critical); also a borrow-cost/short-availability signal | Short interest, borrow data |
| 9 | **Text: filings similarity/lexical density** (Lexical Density 0.688; Positive Similarity of Filings) | Investors fail to read changes in boilerplate (Cohen-Malloy-Nguyen "Lazy Prices", 2020) | One strong paper, plausible mechanism | Needs filing text with accurate acceptance timestamps and NLP; small sample of independent evidence; high implementation risk | EDGAR text (gap 1) |
| 10 | **Pairs trading with stocks** (0.634) | Relative-value convergence (Gatev-Goetzmann-Rouwenhorst 2006) | Documented but decayed sharply after publication | Daily turnover, selection of pairs is itself a multiple-testing problem; reversal in disguise | Prices |
| 11 | **Size** (Small Capitalization Premium, 0.747) | Illiquidity and risk premium (Banz 1981) | Weak since the 1980s in US on a risk-adjusted basis | Capacity, borrow costs and costs kill it for a long-short book; use only as a control, not an alpha | Prices, market cap |
| 12 | **Accruals, earnings quality, R&D** (Accrual Anomaly -0.272, Earnings Quality -0.18, R&D 0.354) | Investors fixate on earnings, ignore accruals (Sloan 1996); R&D capitalisation | Anomaly decayed after publication; the list itself shows negative Sharpes | Treat as low-prior features inside a quality composite, not stand-alone strategies | PIT fundamentals |
| - | **Index/calendar and trivia** (January Barometer, Payday, Turn of the Month, Option-Expiration Week, Soccer Clubs, 12-Month Cycle, ESG momentum, Overnight Anomaly) | Weak or untestable mechanisms; index-level (not cross-sectional) | Small samples | **Skip.** Cannot be used for a cross-sectional book and are textbook data-mining. |
| - | **Futures/FX/crypto rows** (Time-Series Momentum 0.576, FX carry 0.254, Commodity term structure 0.128, Crypto rebalancing premium 0.698) | Real risk premia (trend, carry, roll yield, volatility harvesting) | Strong for TSMOM and carry | Different asset class; belong to the futures extension (gap 6) | Futures data |

Cross-cutting guidance:

- **Realistic expectations.** Treat the lists' Sharpe values as upper bounds. A published anomaly typically shows lower out-of-sample returns after publication, higher costs than assumed, and capacity limits. Our registry should record a *prior net Sharpe haircut* per family (for example start at 50% of published gross and set a hard fail on costs from our own model) so that a family which only works gross is rejected at G1 rather than discovered after live drawdown.
- **Combine, don't cherry-pick.** The 'Combining ...' rows (Momentum and Reversal with Volatility; FSCORE with Reversals; Smart Factors with Market Portfolio) all support the same idea: combining weakly correlated anomalies raises Sharpe more than tuning any one. That matches our IC-triage then ridge/GBM stack: feed the families as *features* (with IC and turnover screened) rather than as separate strategies.
- **Independent-bet arithmetic.** Yearly or monthly rebalanced factors give 10 to 100 independent observations a decade; the Sharpe estimator's standard error is therefore large. Use the PSR/DSR machinery we already have and report confidence intervals, not point Sharpes.

---

## 4. Proposals for our system

Ranked by expected value per unit effort and by how much each unblocks other items. All are consistent with the existing contracts (PIT panel, target-weights contract, ledger as trial counter).

### P1. Point-in-time vendor adapters with an as-of read contract (Gap 1)

- **Rationale.** The strongest anomalies in section 3.2 (profitability, investment, value, filings text) need PIT fundamentals; without them our alpha universe is limited to price-only factors, which are the most crowded. Free sources (EDGAR XBRL, ALFRED vintages) let us build PIT correctly at zero data cost; paid price data fix survivorship. Reasoning from basics: any feature computed from information not yet public at the decision time overstates IC; the cost of a leak is a strategy that cannot work live.
- **From.** awesome-quant (edgartools, canli-pit-lake, pystlouisfed/fedfred, tiingo, exchange_calendars, edgar-traps as a failure-mode checklist), awesome-fintech (EDGAR Tools, FRED).
- **Fits.** `data.sources` (new vendor modules) plus `data.pit`; amends SPEC-01.
- **Interface sketch.**
  ```python
  class FundamentalsSource(Protocol):
      def facts(self, tickers: Sequence[str], as_of: pd.Timestamp) -> pd.DataFrame:
          """Long format: ticker, concept, period_end, value, filed_at, accepted_at,
          form, is_restatement, vintage_id. Only rows with accepted_at <= as_of."""
  def available_at(row) -> pd.Timestamp: ...   # accepted_at + conservative lag (next session open)
  class PricesSource(Protocol):
      def bars(self, tickers, start, end, as_of) -> Panel   # raw + split/dividend factor history known at as_of
  ```
- **Acceptance.** (a) Every fundamentals row used in a feature has `available_at <= decision_time` (property test over the whole panel); (b) a restated value is invisible before its restatement filing and replaces the prior value after; (c) delisted tickers appear in the as-of universe for dates before delisting; (d) a "truncate-and-recompute" test (see P2) passes on fundamentals-based features; (e) vendor outputs reconciled against a second source with tolerance report.
- **Effort.** L.
- **Dependencies.** edgartools (pin), a paid or free price vendor, exchange_calendars.
- **Risks.** XBRL tag heterogeneity (revenue defined differently by company); rate limits; restatement data is sparse in free sources; vendor licensing terms for storing data; EDGAR acceptance times in Eastern time and after-hours filings; silent schema changes. Mitigate with raw-snapshot caching and hash-stamped snapshots.

### P2. Causality fuzz test (look-ahead detector) as a CI gate (Gap: validation)

- **Rationale.** Look-ahead bugs are the cheapest way to produce a spectacular, false backtest. A black-box property check does not need to understand the code: if features at date t change when data after t are deleted or randomised, the feature is non-causal. The recent audit tools in awesome-quant (lookahead-free, pit-release-gate, backtest-audit-kit, rulelint, canli-backtest) are converging on this, which is a signal that it is the practical test.
- **From.** awesome-quant audit cluster (concept only, I did not read the code).
- **Fits.** `research.forensics` plus tests; extends `docs/04_validation_protocol.md` gate G0 and SPEC-02/03.
- **Interface sketch.**
  ```python
  def causality_check(feature_fn, panel, cut_dates, *, perturb="truncate"|"shuffle_future") -> CausalityReport
  def incomplete_cross_section_check(panel, release_calendar) -> pd.DataFrame  # share of universe with data at signal time
  ```
- **Acceptance.** For each registered feature and label-free signal: output at `t` is bit-identical when all rows with `date > t` are removed, for at least 20 random cut dates; a deliberately leaky feature (forward return) is detected; the cross-section check flags a synthetic feed where 30% of tickers arrive late.
- **Effort.** S.
- **Dependencies.** None.
- **Risks.** Features with expanding statistics fitted across the panel (z-scores using the full-sample mean) fail correctly but need an explicit "fit on train only" path; false positives from floating-point reductions order (use tolerance or deterministic reductions).

### P3. Cross-sectional factor risk model (Gap 2)

- **Rationale.** Gross exposure alone does not control risk; an equity long-short book can be 50 stocks all long the same latent factor. A factor model splits risk into systematic and specific parts, enables beta/sector/style neutrality as *constraints*, supports risk attribution and enables residual momentum (rank 4 in section 3.2). From first principles: covariance estimation with N stocks and T observations is ill-conditioned (N approaches T); a K-factor structure reduces the parameters from N^2/2 to about N*K and is the standard remedy.
- **From.** awesome-quant (Riskfolio-Lib, skfolio, factorlasso, alphalens-reloaded as references). No library to adopt; implement.
- **Fits.** New `risk.factor_model` package; new SPEC-08 (or extend SPEC-05); consumed by `portfolio.constraints` and the optimiser.
- **Interface sketch.**
  ```python
  class FactorModel(Protocol):
      def fit(self, returns: pd.DataFrame, exposures: pd.DataFrame, caps: pd.Series, as_of) -> FactorFit
  @dataclass
  class FactorFit: factor_returns: pd.DataFrame; factor_cov: np.ndarray; specific_var: pd.Series; r2: pd.Series
  def risk_decomposition(weights: pd.Series, fit: FactorFit) -> RiskReport  # total, systematic, specific, per-factor
  def portfolio_cov(fit, universe) -> np.ndarray   # B F B' + diag(specific)
  ```
  Estimation: per-date WLS (weights sqrt of market cap), industry dummies with a cap-weighted sum-to-zero constraint, style factors z-scored within date, factor covariance by EWMA with shrinkage, specific variance by EWMA of residuals with a Bayesian shrink to a size bucket.
- **Acceptance.** (a) On synthetic data with planted factors, recovered factor returns correlate above 0.95 and R-squared is within tolerance of truth; (b) predicted portfolio volatility is within ±15% of realised volatility out of sample on synthetic data; (c) bias statistic (std of standardised returns) near 1; (d) agreement with Riskfolio-Lib or a plain NumPy reference on a fixed small case; (e) constraint "net beta between ±0.05" achieved by the optimiser.
- **Effort.** M.
- **Dependencies.** P1 (market caps, industry classification, fundamentals for value/quality exposures); numpy/scipy.
- **Risks.** Look-ahead via exposures computed with future data (apply P2); unstable betas; industry classification history (PIT); factor choice is a researcher degree of freedom (log as a trial); estimation noise in specific risk for illiquid names.

### P4. Constrained, cost-aware optimiser on cvxpy (Gap 8)

- **Rationale.** Our current allocators (EW, inverse-vol, ERC, HRP, MVO-LW) handle sizing but not trade-off with costs and constraints. A turnover-penalised convex program (alpha minus risk minus cost) with exposure constraints is the canonical way to convert a signal into trades that survive costs; it is a QP, for which robust solvers exist. Hand-rolling one is a correctness risk with no upside.
- **From.** awesome-quant and awesome-systematic-trading (cvxpy, PyPortfolioOpt, Riskfolio-Lib, skfolio, fortitudo.tech).
- **Fits.** `portfolio.allocators.cvx_mvo`; hooks into `constraints`; SPEC-05.
- **Interface sketch.**
  ```python
  def solve_target(alpha: pd.Series, cov: CovLike, w_prev: pd.Series, *,
                   risk_aversion: float, cost_model: CostModel,
                   gross_max: float, net_bounds: tuple, name_cap: float,
                   factor_bounds: dict[str, tuple[float, float]] | None,
                   turnover_max: float | None) -> SolveResult  # weights, status, binding constraints, dual values
  ```
  Objective: maximise alpha'w - (lambda/2) w'Σw - cost(w - w_prev), where the cost term is a convex piecewise-linear or power-1.5 approximation of sqrt-impact.
- **Acceptance.** (a) Reproduces closed-form MVO when constraints are slack; (b) feasibility fallback returns previous weights and logs the reason; (c) KKT residual below tolerance; (d) turnover with the cost term is monotonic in cost scale; (e) allocator choice is registered in the ledger as a trial.
- **Effort.** M.
- **Dependencies.** cvxpy, a solver (OSQP/Clarabel), P3 for factor constraints.
- **Risks.** Over-fitting through constraint tuning; solver nondeterminism across versions (pin; store solver status); convex approximation of impact differs from the backtester's actual cost, so test the realised-versus-modelled gap.

### P5. Real broker adapter hardened against failure (Gap 3)

- **Rationale.** The risk in going live is not the strategy but operations: duplicate orders after a reconnect, ghost positions after a missed fill, a gap between internal and broker state. From basics: every live bug must be reconcilable, so every submitted order needs a stable client id, every start needs reconciliation, and every anomaly must trip a fail-closed latch (we have one).
- **From.** awesome-systematic-trading (ib_insync), awesome-quant (ibkr-httpapi uses ib_async, midas-core, Deadlatch for fail-closed design), EliteQuant (IB-era list).
- **Fits.** `execution.broker` implementations `IbAsyncBroker`, `AlpacaBroker`; SPEC-06; runbook in `docs/05_operations.md`.
- **Interface sketch.**
  ```python
  class BrokerAdapter(Broker):
      def submit(self, order: Order, client_id: str) -> Ack          # idempotent on client_id
      def positions(self) -> pd.Series; def open_orders(self) -> list[Order]
      def reconcile(self, expected: Positions) -> list[Break]        # run at startup and after every fill
      def heartbeat(self) -> HealthStatus                            # feeds the kill switch
  ```
- **Acceptance.** Against a fake broker server that injects faults: duplicate submissions create one order; a dropped connection mid-submit ends in a reconciled state; a position break larger than threshold latches the kill switch; paper account run for N sessions with zero unresolved breaks.
- **Effort.** M.
- **Dependencies.** ib_async (or alpaca-py); a paper account.
- **Risks.** Library maintenance changes (keep a thin wrapper); market-data subscriptions; API pacing limits; time zones and corporate-action adjustments in broker positions; rounding of fractional shares; compliance with account type (pattern-day-trader, short availability).

### P6. Overfitting statistics beyond DSR: PBO/CSCV, CPCV and stepdown tests

- **Rationale.** DSR and FDR handle trial counts under assumptions. PBO (probability of backtest overfitting via combinatorially symmetric cross-validation), combinatorial purged CV (many OOS paths rather than one) and Romano-Wolf or White-style stepdown tests handle selection among *correlated* strategies, which is our situation (families share features). Several entries in the audit cluster (purgedcv, factor-qc, TokIO, Perception-XAlpha Lite, invinoveritas) implement exactly these, a sign they are the practical toolkit.
- **From.** awesome-quant (purgedcv, factor-qc, TokIO, backtester-mcp, mlfinlab as a pointer only).
- **Fits.** `research.stats` and `research.cv`; SPEC-03; validation protocol gates G2-G3.
- **Interface sketch.**
  ```python
  def pbo_cscv(returns_matrix: pd.DataFrame, n_splits: int = 16) -> PBOResult
  def cpcv_paths(n_groups: int, k_test: int, purge: int, embargo: int) -> Iterator[Split]
  def stepdown_pvalues(excess_returns: pd.DataFrame, n_boot: int, block: int) -> pd.Series   # Romano-Wolf style
  ```
- **Acceptance.** On pure-noise strategies PBO is near 0.5 and stepdown rejects at the nominal rate (simulation); on a planted-signal strategy PBO is low; CPCV path count equals the combinatorial formula and no train row overlaps a test label horizon.
- **Effort.** S to M.
- **Dependencies.** None beyond numpy; our existing purge logic.
- **Risks.** Misuse (PBO needs the *full* set of tried variants, so it depends on honest trial logging); block bootstrap length choice; heavy compute for many strategies.

### P7. Strategy-family replication backlog with decay priors (section 3.2)

- **Rationale.** The most reliable source of daily-equity alpha is a diversified blend of published anomalies with real mechanisms, implemented honestly and with costs. Starting from a ranked backlog avoids searching blindly (each search consumes statistical power). A prior haircut turns marketing Sharpes into planning numbers.
- **From.** awesome-systematic-trading (strategy table); awesome-quant (alphalens-reloaded, Qlib Alpha158 as feature checklist).
- **Fits.** `strategies.registry` entries and configs; SPEC-04; each family gets a pre-registration file under `docs/` or `configs/` stating mechanism, expected sign, horizon, universe and prior net Sharpe.
- **Interface sketch.**
  ```python
  @register_family(name="quality_gp", mechanism="gross profitability", expected_sign=+1,
                   horizon=63, prior_net_sharpe=0.3, requires=["fundamentals_pit"])
  def quality_gp(panel) -> pd.DataFrame  # cross-sectional score per date, causal
  ```
- **Acceptance.** Each family passes P2; produces IC, turnover and decile spreads via `research.ic`; registers a trial in the ledger; family correlation matrix reported; a family whose net Sharpe after our cost model falls below the prior's lower bound is rejected at G1.
- **Effort.** M (per batch of three to four families; ordering: low-vol/BAB, quality, asset growth, residual momentum, then reversal).
- **Dependencies.** P1 and P3 for quality/investment/residual families; the price-only ones can start now.
- **Risks.** The lists' own Sharpes invite anchoring; many families are correlated (value, quality, investment share fundamentals); the more families tested, the more the DSR penalty bites, which is the point.

### P8. Run manifest and hash-chained ledger (Gap 4)

- **Rationale.** For multiple-testing correction to mean anything, the trial record must be complete and tamper-evident. A manifest ties each result to exact code, data and config; a hash chain makes silent deletion of failed trials detectable. Pre-registering the *kill criteria* before a run (the falsification-ledger idea) prevents post hoc rationalisation.
- **From.** awesome-quant (falsification-ledger, autonomous-audit, SmartMoney-Cub/SHORTLIST "run envelopes", LR-AutoInvest revision checks).
- **Fits.** `research.ledger`; SPEC-03.
- **Interface sketch.**
  ```python
  @dataclass
  class RunManifest: run_id; git_sha; lock_hash; config_hash; data_snapshot_hash; seeds; started_at
  def append(entry: LedgerEntry) -> str  # entry includes prev_hash; returns this_hash
  def verify_chain(path) -> bool
  def preregister(hypothesis: str, kill_criteria: dict, *, locked_at) -> str   # must precede first result
  ```
- **Acceptance.** Editing or deleting any past row makes `verify_chain` fail; re-running with the same manifest reproduces metrics bit-for-bit (or within a declared tolerance); a result without a prior pre-registration cannot be promoted past G1.
- **Effort.** S.
- **Dependencies.** None.
- **Risks.** Hash chain gives integrity, not truth (the researcher can still fail to log); keep the ledger append-only in a location the research code cannot rewrite; data snapshot hashing cost for large Parquet sets (hash file manifests, not contents).

### P9. Live operations metrics and alarms (Gap 5)

- **Rationale.** A live strategy decays or breaks silently; the only defence is quantitative monitoring of whether reality matches the backtest assumptions: costs, fills, signals, data. From first principles, monitor the *assumptions that the profit depends on*.
- **From.** awesome-quant (yliveticker Grafana compose as a pattern, fincore/quantstats for reports, Deadlatch audit log idea); gap largely unaddressed by the lists.
- **Fits.** `monitoring` (listed in our synthesis table) plus `live.runner`; SPEC-06; runbook.
- **Interface sketch.** Daily JSONL metric record: `{date, realised_slippage_bps, modelled_slippage_bps, ic_rolling_20d, ic_expected, feature_psi: {name: float}, position_breaks: int, data_age_s: {source: float}, gross, net, beta, dd, kill_switch_state}`; thresholds in config; alarm levels `warn`/`halt`.
- **Acceptance.** Injected faults (stale data, doubled slippage, feature drift, position break) each raise the expected alarm in a replay; halt-level alarms latch the kill switch; the metrics file is sufficient to recompute a daily P&L attribution.
- **Effort.** M.
- **Dependencies.** P5 for real fills; any dashboard tool is optional.
- **Risks.** Alarm fatigue (calibrate thresholds from the paper-trading period); drift statistics on small samples; the dashboard becoming the focus rather than the alarms.

### P10. LLM-signal contamination guard and read-only MCP interface (Gap 10)

- **Rationale.** An LLM that has seen the evaluation period can reproduce the outcome from memory, so backtests of LLM signals on pre-cutoff dates measure recall, not forecasting. Separately, exposing research state to agents through a *read-only* tool interface lets them help without being able to place orders. Both reduce risk while enabling the agent layer.
- **From.** awesome-quant (Evidence Deflator, TraderHarness, Deadlatch, midas-core, thesis-ci, AutoHypothesis/AgentQuant for the sealed-holdout pattern).
- **Fits.** `signals.agent_gate` (extend `AgentSignal` with provenance); new `agents.mcp_server`; SPEC-04.
- **Interface sketch.**
  ```python
  @dataclass
  class AgentSignal: ... ; model_id: str; model_cutoff: date; prompt_hash: str; evidence_ids: list[str]
  def eligible_dates(signal: AgentSignal, panel_dates) -> pd.DatetimeIndex  # only dates after cutoff + margin
  # MCP tools (read-only): get_ledger(run_id), ic_report(feature), data_quality(date), positions(), forensics(run_id)
  ```
- **Acceptance.** Evaluation and promotion calculations exclude pre-cutoff dates for any LLM-derived input; a signal lacking evidence ids or a prompt hash is rejected by the gate; the MCP server exposes no write or order tool (test enumerates the tool list); prompt-injection text in a filing cannot change a tool call (unit test with hostile fixtures).
- **Effort.** M.
- **Dependencies.** Official `mcp` SDK only.
- **Risks.** Model cutoffs are not exactly known (use a safety margin); post-cutoff history is short, so statistical power is low, and LLM cost per test is high; any text from filings is untrusted input.

### P11. Trading calendars and session model as a first-class dependency

- **Rationale.** Calendar errors (half-days, holidays, early closes) silently shift labels and fills by a day, which looks like alpha or loss. Use the well-tested library rather than hand-rolled holiday tables.
- **From.** awesome-quant (exchange_calendars, pandas_market_calendars, market-prices).
- **Fits.** `data` (session index), `backtest` (next-open resolution), `live.runner` (schedule); SPEC-01/06.
- **Interface sketch.** `Sessions(exchange: str).next_open(ts) -> Timestamp`, `.is_session(date)`, `.offset(date, n)`.
- **Acceptance.** Label horizons and fills computed through `Sessions` agree with a hand-checked set of holiday and half-day cases; the runner refuses to trade on non-sessions.
- **Effort.** S.
- **Dependencies.** exchange_calendars.
- **Risks.** Library updates change holiday data (pin and record the version in the manifest).

### P12 (deferred). Vol-surface fitting

SVI fit plus butterfly/calendar arbitrage checks and Greek-attributed P&L (py_vollib as test-only oracle; pysabr/StochVolModels as references). Effort M; defer until an options sleeve exists, since option quote quality dominates the error.

### P13. Instrument-schema extension for futures and perpetuals (Gap 6)

- **Rationale.** The documented anomalies with the clearest premia in the list (time-series momentum, carry, term structure) live in futures. To keep the architecture honest, the data and cost layers must express multipliers, ticks, expiries, roll rules and funding before anyone writes a futures strategy.
- **From.** awesome-systematic-trading (pysystemtrade reference, strategy rows), awesome-quant (TrendFollowingSystems, ccxt, perp-funding-collector, commitments-of-traders).
- **Fits.** `data.schema` (`Instrument`), `costs`, `backtest`; SPEC-01/05/06.
- **Interface sketch.**
  ```python
  @dataclass
  class Instrument: symbol; kind: Literal["equity","future","perp"]; multiplier: float; tick: float
                    expiry: date | None; roll_rule: RollRule | None; funding: FundingModel | None
  def continuous_series(contracts, roll_rule, adjust="ratio"|"difference") -> pd.Series   # PIT: roll decision known ex ante
  ```
- **Acceptance.** Roll dates are determined only from data available before the roll; P&L on a rolled position equals the sum of per-contract P&L (no phantom gains from back-adjustment); funding accrual matches a hand computation.
- **Effort.** L.
- **Dependencies.** A futures data source (paid); ccxt for crypto.
- **Risks.** Back-adjusted prices used for returns versus raw prices for risk; margin and venue risk are new; copyleft code (pysystemtrade, freqtrade) must not be copied.

---

## 5. Do NOT adopt

| Item | Reason |
|---|---|
| Any "70.9% accuracy" / "AI trading OS" / multi-agent debate framework (TradingAgents-style, AI Quant Agents, Orallexa, DeepAlpha, Lumina Capital, QuantDinger, PRISM-INSIGHT) | Classification accuracy is not P&L; no net-of-cost holdout shown in the descriptions; LLM-in-the-loop for alpha is untested for contamination; adds supply-chain surface. |
| OpenBB as a dependency | Likely AGPL (verify); large tree; duplicates vendor access we can do directly. |
| Whole-system crypto bots (freqtrade, jesse, OctoBot, hummingbot) | Copyleft (freqtrade is GPL-3, verify), strategy and execution fused, outside v1 scope. |
| pysystemtrade, FinancePy code reuse | GPL-3 (verify): reimplement concepts, do not copy code. |
| mlfinlab | Commercial/closed since its relicensing (verify); implement from the book as we already do. |
| Deep-learning/RL price-prediction repos (EliteQuant "Quantitative Model" section, FinRL, deepstock, LSTM projects) | Already excluded in `docs/03_research_synthesis.md` section 3.4; no evidence of net-of-cost edge. |
| Original pyfolio/empyrical/alphalens/zipline | Archived by their company; use only as references (the "-reloaded" forks exist but add no value over our `research.stats`). |
| yfinance, investpy, googlefinance, yahoo-finance and other scrapers as production data | Unofficial endpoints, revised and survivor-only data, terms-of-service risk. |
| Third-party MCP servers for market data (financekit-mcp, tradingview-mcp and similar) | Unvetted code in the agent's tool path; we expose our own read-only server instead (P10). |
| Calendar/trivia strategies (January barometer, payday, soccer clubs, option-expiration week) | No cross-sectional use; data-mining prone. |
| Quant-Developers-Resources and awesome-fintech content | Interview prep and payments infrastructure, not relevant. |
| Sorting strategies by listed Sharpe | Selection on outcome; see section 3.2 (the same table contains Sharpe of about 0 for plain momentum and negative for accruals). |
| ArcticDB (as a default store) | Source-available licence (verify) and unnecessary for daily bars; keep DuckDB/Parquet. |
| Hosted free-tier data APIs on the critical path (Massive, AxionQuant, Financial Data, etc.) | Free tiers vanish and limits change; acceptable for cross-checks only. |
