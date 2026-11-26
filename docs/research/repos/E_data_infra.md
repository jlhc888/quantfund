# E — Data infrastructure, vendor access, MCP servers, storage, 13F/insider, fraud

Group E review of 15 repositories, written against our design (`docs/01`–`05`, SPEC-01..07). All repos were read as untrusted data: shallow clones, nothing executed. Paths are relative to each repo root under `scratchpad/forks/<repo>/`.

**What our system has today.** SPEC-01 defines contract C1 (a long `(date, symbol)` Panel with `available_at`), `Panel.as_of(t)`, `validate_panel` with 8 checks, a versioned `ParquetStore` with DuckDB, and a `DataAdapter.fetch(symbols, start, end) -> Panel` protocol implemented by `CSVAdapter` and `YFinanceAdapter`. Both adapters set `available_at = close + 15 min` (`src/quantfund/data/adapters/__init__.py::_finish`). Principle D1 in `01_first_principles.md` says storage is bitemporal, but in practice C1 only covers price bars. We have no contract for **events or facts**: fundamentals, filings, holdings, insider trades, corporate actions. Every alternative-data idea in this group runs into that gap.

---

## 1. Group summary

| Repo | What it is | Quality (1-5) | Verdict | Best idea in one line |
|---|---|---|---|---|
| **OpenBB** | Multi-provider financial data platform (Python, Apache-2.0) with standard models, fetchers, REST and an MCP server | 4 | Adopt ideas | Fetcher "TET" pattern (transform_query → extract → transform_data) against a per-domain standard query and data schema, with a built-in conformance `test()` |
| **Equibles** | Self-hosted .NET SEC/XBRL/13F/Form 4 scraper and MCP server (AGPL) | 4 | Adopt ideas | Facts keyed by accession number (vintages never collapse), amendment supersession by accession, raw and repaired values stored side by side |
| **fonrex** | Self-hosted FastAPI data API for EU equities (AGPL), many scraped providers | 4 (eng.) / 2 (sources) | Adopt ideas | Validation by median consensus across providers, daily "canary" assets with expected ranges, Yahoo statements checked against SEC/ESEF filings |
| **openbb-workspace-bench** | Benchmark harness for agents driving OpenBB Workspace over MCP | 4 | Adopt idea | Graders certified by mutation: every invalid-solution archetype must fail with the issue code that names its defect |
| **financial-services** | Anthropic reference agents, skills and MCP connector manifests for FSI | 4 | Adopt idea (agent layer) | Tiered isolation: the reader of untrusted documents has no tools or connectors, a critic re-verifies against trusted MCPs, only the resolver can write |
| **tparquet** | PCODEC codec for Parquet (numeric time series), with forks of the readers | 4 | Reference only (later) | Most of the gain comes from tuned *standard* Parquet encodings (DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT), with no lock-in |
| **funds_fraud_alert** | Statistical fraud detectors for Brazilian funds (CVM data) | 3 | Adopt idea | Injection eval: plant each anomaly into a synthetic universe and report recall and the false-positive rate on clean funds per detector |
| **findatapy** | Unified market-data request object across Bloomberg, FRED, Quandl, etc. | 3 | Reference only | Every series carries a "cut" (NYC/LDN/TOK close time) as metadata, which is exactly the source of `available_at` |
| **hedgefundwatcher** | 13F/13D/Form 4 tracker with Telegram alerts | 3 | Reference only | Positions keyed by `(cusip, putCall, sshPrnamtType)`; a polite EDGAR client (UA, 429/5xx retry honouring Retry-After) |
| **ib_fundamental** | Parses IB/Refinitiv fundamental XML into pandas | 3 | Reference only | Keeps the source-document date (`date_10K`/`date_10Q`) and `reportType` per statement period |
| **hedgefund13ftracker** | Flask/SQLite 13F tracker for 20 funds | 3 | Reference only | Heuristic for unit errors: if the median implied price is below $1, the filing is in $ thousands |
| **design-data-infra-for-agents-labs** | Two teaching notebooks (governed retrieval, reliable agent execution) | 2 | Reference only | Business-action identity separate from attempt identity, plus an `UNKNOWN_OUTCOME` state reconciled before any replay |
| **efinance** | Scraper for EastMoney (China) | 2 | Skip | Nothing to reuse; see red flags |
| **stock-market-mcp-server** | README and `server.json` for Equibles' hosted MCP | 1 | Skip | Marketing for a hosted tier; no code |
| **Hedgefund13f** | Static React page of hand-curated 13F "insights" | 1 | Skip | None; the data is hard-coded narrative |

---

## 2. Per-repo analysis

### 2.1 OpenBB (quality 4, adopt ideas)

**Purpose.** A data integration layer. Many "providers" (SEC, FRED, CBOE, FINRA, Fama-French, ...) sit behind one set of standard data models, exposed as a Python SDK (`obb.equity.price.historical(...)`), a FastAPI REST app, and an MCP server.

**Architecture.**
- `openbb_platform/core/openbb_core/provider/abstract/` holds the four abstractions.
  - `QueryParams` and `Data` are Pydantic models (`data.py`: `extra="allow"`, alias generator camelCase→snake_case, a per-provider `__alias_dict__` mapping vendor field names onto standard names).
  - `Fetcher[Q, R]` is a generic class.
  - `Provider` is a name, a list of credentials and a `fetcher_dict` mapping model name to Fetcher.
- `standard_models/` contains about 150 domain schemas: `equity_historical.py`, `insider_trading.py`, `form_13FHR.py`, `institutional_ownership.py`, `equity_ftd.py`, `equity_short_interest.py`, `compare_company_facts.py`, ... Each one pairs a `XQueryParams` with a `XData`. Provider models subclass both and add vendor-specific fields.
- `query_executor.py` resolves provider → fetcher, filters credentials to those the provider declares (credential names are prefixed `"{provider}_{key}"`, see `provider.py`), and runs the fetcher.
- Results come back wrapped in `OBBject` (`app/model/obbject.py`), which carries `results`, `provider`, `warnings` and `extra` metadata, and has `to_df()`, `to_polars()` and `to_llm()`.

**Best ideas, with evidence.**
1. **TET fetcher contract** (`abstract/fetcher.py`). Every fetcher implements three static stages:
   - `transform_query(params) -> Q` validates and normalises the request.
   - `extract_data(query, credentials) -> Any` returns the *raw* vendor payload, sync or async. `__init_subclass__` enforces that at least one variant exists.
   - `transform_data(query, raw) -> list[D]` maps the payload onto the standard schema.

   `fetch_data` simply chains the three. The important part is the built-in `Fetcher.test()`. It asserts that the query round-trips, that the raw data is non-empty and **not already transformed** (`issubclass(type(data[0]), cls.data_type) is False`), and that the output is typed as the declared return type. This is a conformance test that every vendor adapter inherits for free. Our `DataAdapter.fetch` collapses all three stages into one opaque call. That makes it impossible to (a) cache or archive the raw payload for audit and replay, or (b) unit-test the mapping from a recorded fixture without network access.
2. **Standard model + provider extension.** The standard `EquityHistoricalData` has the minimal fields (date, OHLCV, vwap). A provider subclass adds `adj_close`, `split_ratio` and so on. Consumers code against the standard fields only. This matches our rule that "vendor formats never leak past this boundary", but it makes the boundary a typed schema instead of a docstring.
3. **SEC rate limiting as a process-wide singleton** (`providers/sec/openbb_sec/utils/ratelimit.py`: `sec_rate_limit()` plus `sec_amake_request`). Every EDGAR call goes through one limiter. SEC's fair-access policy is about 10 requests/second with a declared User-Agent.
4. **`accepted_date` is exposed** in the SEC company-filings model, mapped from EDGAR's `acceptanceDateTime` (`providers/sec/openbb_sec/models/company_filings.py:97`). This is the correct knowledge timestamp for any SEC document.
5. **Standalone-quarter derivation** (`utils/frames.py::_derive_standalone_quarters`). Q4 is derived as FY minus the 9-month YTD figure along the cumulative chain, because no 10-Q is filed for Q4. We will need the same logic for XBRL flows.
6. **MCP server with tool discovery** (`extensions/mcp_server/README.md`, `app/discovery.py`). The full tool catalogue sits behind a few discovery tools (search, then `call_tool`). This keeps the initial tool list small (token budget) and stays stateless across clients. There is also a `--allowed-categories` allowlist and token auth (`app/auth.py`), and the server binds to 127.0.0.1 by default.

**Red flags (important for PIT).**
- **Restatement look-ahead by design.** `utils/frames.py::_dedup_latest_filed` keeps "the most recently filed value per (symbol, unit, period, span)". Its docstring says the latest filing wins "so the reference value is used rather than an early estimate". That is the right choice for a terminal and the wrong one for a backtest: a 2019 signal would see a 2021 restatement.
- **Form 4 "filing_date" is not the filing date.** `utils/form4.py:242` sets `filing_date = signature_date or periodOfReport`. The signature date is on or before the EDGAR acceptance date, often by 1–2 business days, so using it as `available_at` leaks future information. The *transaction* date is earlier still.
- **The 13F standard model has no filing or acceptance date.** `standard_models/form_13FHR.py` exposes only `period_ending` (quarter end). A naive join puts holdings in the backtest about 45 days early.
- **`Data` uses `extra="allow"` and `strict=False`.** That is good for flexibility, but silent type coercion and unknown fields pass through. For our core contract we want `extra="forbid"` on the standard part.
- Heavy dependency tree. Taking `openbb` into the core would contradict our "runs with zero paid data and few deps" principle. The license is Apache-2.0, so copying patterns is fine.

### 2.2 Equibles (quality 4, adopt ideas; mostly C#)

**Purpose.** A self-hosted "Bloomberg for agents": scrapers for SEC filings and XBRL, 13F, Form 3/4/5 and Form 144, 13D/G, congressional trades, FINRA short data, FRED, CFTC and CBOE, stored in Postgres and served as 64 MCP tools (108 on the hosted tier). About 3,500 `.cs` files, organised as modules per domain: `*.Data` (EF models), `*.Repositories`, `*.HostedService` (scrapers), `*.Mcp` (tools).

**Best ideas.**
1. **Facts keyed by vintage.** `src/Equibles.Sec.FinancialFacts.Data/Models/FinancialFact.cs` has a unique index on `(CommonStockId, FinancialConceptId, Unit, PeriodStart, PeriodEnd, AccessionNumber, DimensionsKey)`. Every row also carries `FiledDate`, `Form`, `FiscalYear`, `FiscalPeriod` and `Frame`. Because the accession number is in the key, an original and its restatement are *separate rows*, which is what a bitemporal store needs. `FinancialFactSourcePriority.cs` ranks 10-K/10-Q/20-F/40-F (0) above 8-K/6-K (1) above everything else (2), so a rounded proxy figure never displaces the audited one.
2. **The EDGAR timing subtlety, written down.** The comment in `InsiderTransaction.cs` on `SupersededAccessionNumber` says the original's submission date "can trail the feed's filing date (an after-17:30 submission indexes the next business day), so the accession is the durable link." For us this means **filing date ≠ acceptance time**. A filing accepted at 17:45 ET on day D has filing date D+1. Using acceptance time with a conservative "next session open" rule handles both cases.
3. **Amendment supersession by accession.** Form 4/A rows carry `IsAmendment`, `OriginalFilingDate` and `SupersededAccessionNumber`. 13F restatement amendments keep the original and the amendment as distinct filing rows (`Holdings.Data/Models/InstitutionalFiling.cs` docstring).
4. **Raw and repaired values side by side.** `InsiderTransaction` keeps `ReportedPricePerShare` (exactly as filed, never lost), `PricePerShare` (effective value), `PriceWasRepaired`, `IsPriceValid` and `ParserVersion` (currently 7). A filer who typed the total value into the per-share field gets repaired as reported/shares, and the original stays available for audit and re-processing when the parser improves.
5. **Semantically honest tool descriptions.** `InsiderTrading.Mcp/Tools/*`, `GetInsiderTransactions`, says that only Buy/Sell are open-market conviction trades, and that Award/Exercise/Tax/Gift are compensation mechanics. It also exposes the Rule 10b5-1 flag. The tool is marked `ReadOnly = true` and `maxResults` is clamped between 1 and 500.
6. `docs/technical/scrapers.md`: one shared `RateLimiter` per upstream, `RetryBackoff`, and an `HttpRetry.Send` helper for 429/5xx.

**Red flags.**
- **No `as_of` on any tool.** Every MCP query answers "what is known *now*". Worse, "Owned After is the post-transaction balance restated onto today's split basis". That is today's corporate-action knowledge applied backwards, which is fine for a human reader and look-ahead for a model.
- `FiledDate` is a `DateOnly`, so acceptance time is lost.
- Form 4 amendments *replace* the original's rows. PIT history of what was believed before the amendment is gone.
- AGPL-3.0, .NET 10, Postgres. These are patterns to copy, not a dependency to take.
- Part of the code is an open-core funnel for a hosted product (see 2.13).

### 2.3 fonrex (quality 4 engineering, 2 sources; adopt ideas)

**Purpose.** A self-hosted FastAPI data API for European equities: TimescaleDB, Redis, about 20 fundamental "providers" (`financials/providers/*.py`). Most are HTML scrapers of Boursorama, Zonebourse, Investing, MSN, Morningstar, etc. It also has a Zipline bundle and OpenBB Workspace widgets.

**Best ideas.**
1. **Consensus validation** (`monitoring/validation_layer.py`). For each field it computes the median across providers (`_compute_consensus`, which requires at least `MIN_PROVIDERS_FOR_CONSENSUS = 2`). Any provider value deviating more than `CONSENSUS_DEVIATION_THRESHOLD` (default 0.50) from the median is set to `None` and logged with provider, field, value and deviation. Hard per-field ranges (`FIELD_RANGES`) are checked first. Unit normalisation (`monitoring/units.py::to_ratio`: percent vs fraction per provider, pence vs pounds) happens *before* the comparison.
2. **Canary monitor** (`monitoring/canary_catalog.py`, `canary_monitor.py`). A fixed catalogue of reference assets (AAPL, AIR.PA, BNP.PA, MSFT, TSLA) has plausible ranges per field (for example, AAPL `price ∈ (100, 500)`). A daily APScheduler job checks every provider against it and records health. This is a cheap detector for a vendor silently changing schema, units or tickers.
3. **Cross-check against the primary source** (`financials/sec_check.py`). Annual statements from Yahoo are compared with SEC (and ESEF) filings year by year. Fiscal years are matched by end date within two weeks, agreement means within `SEC_CHECK_TOLERANCE = 1%`, and fields defined differently by the two sources (cash, equity) are explicitly excluded. Results are `match / mismatch / missing_yahoo / missing_sec`.
4. **The listing is the price key.** "Prices are stored per listing, in its currency, dated by trading session; one ISIN can have many listings" (`README.md`, `database/price_series.py`). This is the same idea as our "permanent identifier" in C1, made concrete.
5. **Docs enforced by tests.** `tests/test_docs_consistency.py` fails when a route, migration or module is added without being described in `ARCHITECTURE.md`. Auth fails closed when no key is configured.

**Red flags.**
- The sources are mostly scraped retail websites. That is fragile, often against their terms of service, and unsuitable for production alpha.
- A 50% consensus threshold is very loose. With only two providers the median is their mean, so a symmetric disagreement can never be resolved.
- The ARCHITECTURE file admits "untested paths" (gap detection, DCF consensus).
- It is a single process by design (`WEB_CONCURRENCY=1`), because realtime streams and the scheduler live in memory.

### 2.4 openbb-workspace-bench (quality 4, adopt one idea)

**Purpose.** A Terminal-Bench-style evaluation of agents that build and repair OpenBB Workspace dashboards over MCP. It has 338 deterministic tasks in three tasksets and personas including PM, fund ops, research, trading desk and compliance.

**Best ideas.**
1. **Mutation-certified graders** (`README.md` §Grading Model; `src/workspace_bench/core/mutation_checks.py`, `adversarial.py`). Each grader is certified against twelve archetypes of invalid solutions, such as shifted endpoint data, missing widgets, severed interactions and note-only proof. "Each clean oracle must pass immediately before mutation; every mutant must fail with the issue code attributable to the injected defect. Survivors, wrong-reason failures, or dirty oracles block release." For our validators and PIT checks this is the right standard. Firing on *a* bad example is not enough; a check must fail **for the right reason**.
2. **Sealed eval block and closed-world prompts** (`TASK-SCHEMA.md`). Agents never see the grading criteria, the reference trace or the turn budget. The harness enforces `max_turns`. Strict success is conjunctive: state ∧ trace ∧ runtime.
3. Provenance and a contamination canary for the benchmark itself (`core/provenance.py`).

**Red flags.** None material. It targets the Workspace UI, not alpha, so it is relevant to us only as an evaluation pattern for the future agent layer.

### 2.5 financial-services (quality 4, adopt idea for the agent layer)

**Purpose.** Anthropic's reference FSI agents (Pitch Agent, Earnings Reviewer, GL Reconciler, KYC Screener, ...), packaged both as Cowork plugins and as Managed Agent manifests (`managed-agent-cookbooks/*/agent.yaml`). Data connectors are remote MCP servers: S&P/Kensho and LSEG in `plugins/partner-built/*/.mcp.json`.

**Best idea: tiered trust isolation** (`managed-agent-cookbooks/gl-reconciler/README.md`, `agent.yaml`, `subagents/{reader,critic,resolver}.yaml`).

| Tier | Touches untrusted docs? | Tools | Connectors |
|---|---|---|---|
| `reader` | yes | read and grep only | **none** |
| orchestrator | no | read, grep, glob, dispatch | read-only MCPs |
| `critic` | no | read | read-only MCPs (re-verifies each finding) |
| `resolver` | no | read, write, edit | none |

The reader's only output channel is length-capped, schema-validated JSON (`scripts/validate.py`). Handoffs between agents go through an allowlist with payload validation (`scripts/orchestrate.py`). The disclaimer is explicit: nothing writes to a system of record without human approval. This matches our "agents propose, deterministic systems dispose" rule and is the pattern for any future LLM reading of 10-Ks, news or earnings calls.

**Red flags.** The data comes from paid third-party MCPs. The agents are for analyst work product, not signals, so there is no PIT discipline on retrieval.

### 2.6 tparquet (quality 4, reference only for now)

**Purpose.** It adds a PCODEC codec (pcodec: numeric-aware delta and tick-multiple detection) to Parquet column chunks. Implementations exist in Rust, Go, Python, Java, C++, DuckDB, Trino and DataFusion, plus forks of arrow-rs, parquet-java and Arrow C++. It is backed by a market-data vendor (Aperiodic).

**Best ideas and evidence (`README.md` §How much smaller).** On 151M rows of trades, quotes and L2 books:

| Baseline | Size relative to ZSTD(9) defaults |
|---|---|
| ZSTD(9) with tuned standard encodings | 0.73× |
| + ALP float encoding | 0.68× |
| tparquet | 0.50× |

So about half the gain is available with **standard Parquet**:
- `DELTA_BINARY_PACKED` for timestamps and integer IDs.
- `BYTE_STREAM_SPLIT` for floats.
- `DELTA_BYTE_ARRAY` for strings.
- Prices and sizes stored as exact integers (ticks or lots).

The engineering discipline is also exemplary: a versioned spec (`spec/FORMAT.md`), cross-language conformance vectors (`testdata/`), mutation testing in every language, fuzzed decoders, and readers that "fail with an error and never return wrong data".

**Red flags.**
- Lock-in: no stock reader can open the files. The authors themselves say "use it where you control every reader".
- The vendor has an interest in the format.
- It is irrelevant at our current scale. Daily bars for 3,000 names over 30 years is about 25M rows, a few hundred MB.

### 2.7 funds_fraud_alert (quality 3, adopt the eval idea)

**Purpose.** Detectors over Brazilian CVM fund filings: daily NAV, flows, quotaholders, portfolio composition. It looks for circular flows, phantom assets, valuation smoothing, window dressing and issuer concentration. Findings are labelled "leads, not proof".

**Best ideas.**
1. **Injection evaluation** (`evals/run_eval.py`, `evals/baseline.json`). Each signal is injected into 4 of 40 synthetic funds over 180 days, and the eval reports recall *and* the flag rate on the clean universe. Example: Benford has recall 1.0 but a 10% FPR on clean funds; cross-fund price divergence has recall 1.0 and 0% FPR. This is the same idea as our planted-signal synthetic generator, applied to data-quality detectors.
2. **Valuation-smoothing battery** (`src/analyzers/valuation_smoothing.py`): lag-1 return autocorrelation, stale-price runs, a low-volatility ratio against peers, and excess kurtosis. For *our* data these detect stale or illiquid prints, which inflate Sharpe and understate vol. For allocator due diligence, a persistently high AC(1) is the Getmansky–Lo–Makarov smoothing signature.
3. **Registry vintage warning** (`README.md`): "the registry is a current snapshot while the informe is historical". Pairing today's registry with old months drops funds that existed then. This is survivorship bias in a registry, and it applies equally to our ticker/CIK maps.
4. Window dressing (`window_dressing.py`): month-end and quarter-end return or NAV spikes compared with mid-month.

**Red flags.**
- Fixed thresholds (AC > 0.3/0.5/0.7) are applied across thousands of funds with no significance test and no multiple-testing control. The Benford "risk" result is a χ² p-value at α = 0.05, run per fund, which guarantees false positives at scale.
- Benford is applied to quantities that need not follow Benford.
- `FRAUD_INVESTIGATION_BENCHMARK.md` is an LLM-style planning document, not a benchmark.

### 2.8 findatapy (quality 3, reference only)

**Purpose.** Cuemacro's `MarketDataRequest` (`findatapy/market/marketdatarequest.py`). One request object (data_source, category, tickers, fields, freq, start/finish, **cut**, cache_algo, vendor_tickers, vendor_fields) is dispatched to `DataVendor` subclasses (`datavendorbbg.py`, `datavendorweb.py`, `datavendorfred.py`, ...). `ioengine.py` handles caching to HDF5, Parquet, ArcticDB and Redis, plus cloud filesystems.

**Best ideas.**
- **Ticker-mapping configuration as data** (`findatapy/conf/time_series_tickers_list.csv`). Columns are `category, data_source, freq, tickers, cut, fields, vendor_tickers, local-close, ldn-close`, for example `fx,quandl,daily,EURUSD,NYC,close,FRED/DEXUSEU,5:00pm NYC`. The internal symbol, the vendor symbol and **the observation time of the series** sit in one row. "Cut" is exactly what our adapters should turn into `available_at`. Our current adapters hard-code "close + 15 min" for everything.
- `timeseries/dataquality.py`: percentage of NaN by column and repeated-date counting. These are simple, but we lack the repeated-date check on vendor input before Panel construction.

**Red flags.** Large god-classes (`ioengine.py` is 2,484 lines). Request objects use mutable setters. Caching is keyed by request, with no vintage. It is FX/macro oriented.

### 2.9 hedgefundwatcher (quality 3, reference only)

**Purpose.** A CLI that scans tracked CIKs for new 13F, 13D and Form 4 filings, diffs holdings and sends Telegram alerts. It runs on GitHub Actions daily in Feb, May, Aug and Nov.

**Best ideas.**
- **Correct position identity.** `models.py::Holding.key = (cusip, put_call, amount_type)`, so put options, call options and principal amounts (`PRN`, for converts) are never merged with common shares.
- `sec_base.py`: a mandatory `SEC_USER_AGENT`, a 0.1 s inter-request delay, retry on connection error, 429 and 5xx with `Retry-After` honoured, and atomic JSON writes (`models.py::_write_json_atomic`).
- Real XML fixtures in the tests (`tests/fixtures/13f_sample.xml`, `form4_sample.xml`).

**Red flags.** The ±20% change thresholds are arbitrary. State is kept as "last filing date" only, with no history. Copy-trading is implied as the use case.

### 2.10 ib_fundamental (quality 3, reference only)

**Purpose.** It parses IB TWS `reqFundamentalData` XML (`ReportsFinStatements`, `ReportsFinSummary`, `ReportSnapshot`, `RESC`) into DataFrames (`ib_fundamental/xml_parser.py`, `fundamental.py`).

**Best idea.** For each statement period it extracts the **source-document date** (`date_10K` / `date_10Q` from `.//Source@Date`, `xml_parser.py:125,135`) next to `end_date`, and keeps `reportType` and `asofDate` for EPS, revenue and dividends (`get_div_per_share`, `get_eps`). This is the minimum needed to compute `available_at` from vendor fundamentals.

**Red flags.**
- The statement endpoint returns the vendor's current (restated) view, so it is not PIT for backtests.
- It depends on a live TWS session and on IB continuing to license Refinitiv content. Availability of these report types has been unstable, so verify before relying on it.

### 2.11 hedgefund13ftracker (quality 3, reference only)

**Purpose.** Flask and SQLite. It fetches 13F-HR, 13D/G and Form 4 filings for 20 funds and renders overlap, momentum matrix, new-bets and history views.

**Best ideas.**
- **Unit-error heuristic** (`edgar.py::parse_infotable`). SEC's 2023 amendment made `value` whole dollars, but some filing agents still send $ thousands. If the median of `value/shares` is below $1, the whole filing is multiplied by 1,000. It is a nice example of a cross-field plausibility check.
- Handles both the "SC 13D" and "SCHEDULE 13D" form labels (the Dec 2024 switch), so recent filings aren't silently missed.
- `filing_calendar.py` computes the deadline as quarter end + 45 days, rolled to a business day (it ignores SEC holidays, as it admits).

**Red flags.**
- **Merges puts, calls and shares under one CUSIP** (`parse_infotable` aggregates by CUSIP only).
- Skips 13F-HR/A amendments entirely.
- `prune_old_filings` deletes history.
- CUSIP→ticker comes from *today's* OpenFIGI mapping (`cusip_lookup.py`), which is wrong for renamed or delisted names.
- Filings are sorted by `period_of_report`, not by availability.

### 2.12 design-data-infra-for-agents-labs (quality 2, reference only)

**Purpose.** Two Colab teaching labs. The solution `.py` files and tests referenced in the READMEs are **missing from the clone** (filtered or never committed), so only the READMEs were reviewed.

**Ideas worth keeping.**
- Lab 1 (`README_lab_01.md`): "Relevance is not authority... not permission... not evidence". Hard constraints (entitlement, lifecycle, region) **filter before ranking**, never as soft scores. For us, PIT `available_at <= t` must be a hard filter in any retrieval, never a ranking feature.
- Lab 2 (`README_lab_02.md`):
  - business-action identity separate from attempt identity;
  - durable intent before action;
  - approval scoped to a policy version and amount;
  - an **`UNKNOWN_OUTCOME`** state, with reconciliation before replay ("a retry is not recovery when the action has external side effects").

  Our OMS already has deterministic `client_order_id` (`execution/orders.py:51`) but has no unknown-outcome state.

### 2.13 efinance (quality 2, skip)

A scraper of EastMoney endpoints (`efinance/common/getter.py`).

**Red flags.**
- `verify=False` on HTTPS (`getter.py:153`).
- Default `fqt=1` (forward-adjusted prices, which rewrite history on every corporate action).
- An `@retry` decorator with no backoff policy.
- `efinance/shared/tickflow_prompt.py` **replaces `sys.excepthook` process-wide to print an advert** for a third-party data vendor on connection errors. A library that hijacks global exception handling for marketing is disqualifying.
- The README says it is "not for commercial use".

### 2.14 stock-market-mcp-server (quality 1, skip)

There is no code: only `README.md`, `server.json` and a LICENSE. It is a client setup guide and pricing page for Equibles' hosted MCP (`mcp.equibles.com`, free tier of 100 requests/day). It says "108 tools", but the self-hostable core has 64. If we ever want Equibles-style data, use the open-source core's ideas, not the hosted endpoint.

### 2.15 Hedgefund13f (quality 1, skip)

A single `src/App.jsx` (2,283 lines) of **hard-coded** fund data and narrative. Examples: "Situational Awareness ... ~4x levered long" (a 13F cannot show leverage or shorts), bull/bear "divergences", sector themes. There is no ingestion and no provenance. It reads as LLM-written commentary presented as data. Nothing is reusable.

---

## 3. Synthesis across the group

1. **Every data platform here optimises for "what is true now", not "what was knowable then".** OpenBB keeps the latest filed value; Equibles restates Owned After onto today's split basis and replaces amended rows; the 13F trackers sort by period and use today's CUSIP map; efinance forward-adjusts. Our principle D1 is stricter than any of them. The lesson: **we cannot treat any vendor or platform as a PIT source by default.** The adapter boundary must *create* `available_at` from primary timestamps (acceptance time, cut time, vintage), and must keep every vintage.
2. **The correct timestamps exist in primary data.** EDGAR exposes `acceptanceDateTime` per accession (OpenBB maps it to `accepted_date`). XBRL company-facts rows carry `filed` and `accn`. 13F rows have `periodOfReport` *and* a filing date. Form 4 has transaction date, signature date and acceptance. findatapy's "cut" gives series observation times. A good adapter carries all of them through and picks the *latest* as `available_at`.
3. **Data quality is best done by redundancy, not rules alone.** fonrex's median consensus, canaries and primary-source cross-check, the 13F unit heuristic, and Equibles' raw-plus-repaired columns all point the same way: compare independent views and never destroy the raw value.
4. **Detectors and validators need their own validation.** Workspace-bench mutation certification, tparquet mutation testing and funds_fraud_alert's injection eval all test the tester. That is a natural extension of our planted-signal generator.
5. **MCP is a viable tool layer, but only behind PIT and trust boundaries.** OpenBB's discovery and allowlist keep the tool surface small. financial-services shows tiered isolation. Equibles shows good semantic descriptions. None enforce `as_of`, so ours must, server side.
6. **Storage is not our bottleneck.** Tuned standard Parquet is enough for a long time. Revisit codecs only when tick data arrives.

---

## 4. Proposals for our system (ranked)

### P1. Contract C5: bitemporal Event/Fact table with vintages
- **Rationale.** Every non-price signal (fundamentals, 13F, Form 4, corporate actions, index membership) is an *event with a knowledge time*, and many are revised later. If revisions overwrite, a backtest sees the future. Restatement look-ahead typically inflates fundamental-factor ICs. An append-only fact log with `available_at` plus an `as_of` resolver makes look-ahead structurally impossible, the same way `Panel.as_of` does for bars. This is the precondition for P3–P6.
- **From.** Equibles (accession in the unique key, source priority); OpenBB (as the counter-example in `_dedup_latest_filed`); funds_fraud_alert (the registry-vintage warning).
- **Where.** L1 DATA. New `quantfund/data/events.py`. New SPEC-01 §01.7 "Facts & events (C5)". Update `02_architecture.md` §2.3.
- **Interface.**
  ```python
  # long table, append-only; one row per (entity, field, period, vintage)
  FACT_COLUMNS = {
    "entity": str,          # permanent id (our symbol / PermID), not ticker
    "field": str,           # e.g. "us-gaap:Revenues", "13f:shares", "form4:shares"
    "period_start": "date|NaT", "period_end": "date",   # event/fiscal time
    "value": float, "unit": str, "dims": str,          # dims key ("" = none)
    "source": str, "doc_id": str,                       # e.g. "sec", accession no.
    "source_rank": int,                                 # 0 = audited periodic report
    "event_time": "datetime64[ns, UTC]",                # e.g. transaction date
    "available_at": "datetime64[ns, UTC]",              # knowledge time
    "ingested_at": "datetime64[ns, UTC]", "parser_version": int,
  }
  class FactTable:
      def __init__(self, df: pd.DataFrame): ...          # validates columns, no dup (entity, field, period_*, dims, doc_id)
      def as_of(self, t: pd.Timestamp) -> "FactTable": ...            # available_at <= t
      def latest(self, t: pd.Timestamp, by=("entity","field","period_end","dims")) -> pd.DataFrame:
          """Per key: among rows known at t, min source_rank then max available_at."""
      def to_wide(self, field: str, t_index: pd.DatetimeIndex, how="last_known") -> pd.DataFrame:
          """date x entity matrix where cell(t) = latest(t) value for most recent period_end; ffilled only within staleness_limit."""
  ```
- **Acceptance criteria.**
  - AC-C5.1: `as_of(t)` never returns `available_at > t` (property test).
  - AC-C5.2: inject an original (filed D1, value 100) and a restatement (filed D2 > D1, value 90). `latest(t)` returns 100 for D1 ≤ t < D2 and 90 for t ≥ D2.
  - AC-C5.3: when an 8-K and a 10-Q report the same fact, `latest` prefers the 10-Q (rank 0) once it is available, and the 8-K value before that.
  - AC-C5.4: `to_wide` is causal: shuffling rows with `available_at > t` leaves row t unchanged.
  - AC-C5.5: writing to `ParquetStore` round-trips with versioned metadata.
- **Effort.** M. **Dependencies.** None (pandas, existing store). **Risks.** Entity mapping (ticker→permanent id over time) is the hard part. Without a PIT security master the table is only as good as its joins (see P7). Performance of `latest` over many dates: compute via an as-of merge (`merge_asof` on `available_at`), not by looping.

### P2. Split `DataAdapter` into a TET fetcher with raw-payload archiving and an inherited conformance test
- **Rationale.** The most common silent data bug is in the vendor→schema mapping. Separating extract (network) from transform (pure function) lets us (a) archive raw payloads in the store, so every number is reproducible and re-parseable when the parser improves; (b) test transforms offline on recorded fixtures; and (c) give every adapter one shared conformance suite. Better reproducibility and fewer bad prints directly reduce research false positives and live incidents.
- **From.** OpenBB `abstract/fetcher.py` (TET plus `Fetcher.test`), `abstract/provider.py` (credential declaration); findatapy (vendor_tickers/vendor_fields mapping as config).
- **Where.** L1 `quantfund/data/adapters/`. Amend SPEC-01 §01.6. `CSVAdapter` and `YFinanceAdapter` become fetchers, and `DataAdapter.fetch` stays as a thin façade so callers don't change.
- **Interface.**
  ```python
  class Query(BaseModel, extra="forbid"):
      symbols: list[str]; start: date; end: date
  class Fetcher(Protocol[Q, R]):
      name: ClassVar[str]; credentials: ClassVar[tuple[str, ...]] = ()
      def transform_query(self, params: dict) -> Q: ...
      def extract(self, q: Q, creds: Mapping[str, SecretStr]) -> RawPayload: ...   # bytes/JSON + fetched_at + url
      def transform(self, q: Q, raw: RawPayload) -> Panel | FactTable: ...        # PURE, no I/O
  def run(fetcher, params, store: ParquetStore | None, archive_raw=True) -> Panel | FactTable
  def conformance(fetcher, fixture: RawPayload, params) -> None   # shared test helper
  ```
- **Acceptance criteria.**
  - `transform` is pure: it is called twice on the same fixture with no network (sockets blocked in test) and gives identical output.
  - Output passes `validate_panel` or the FactTable validation with no ERROR.
  - Raw payload sha256 is stored in `meta.json`, and re-transforming the archived raw reproduces the stored dataset bit for bit.
  - Every registered fetcher has a recorded fixture and passes `conformance`.
- **Effort.** S–M. **Dependencies.** pydantic (or dataclasses) for queries. **Risks.** Over-abstraction. Keep it to three methods and do not build a plugin registry until we have 3 or more vendors.

### P3. SEC EDGAR client and `available_at` rules for filings
- **Rationale.** SEC data is free, primary and timestamped, which makes it the best first "real vendor" for fundamentals and alt-data. The edge from filings is small and decays within days, so timing errors of 1–2 days dominate the measured IC. A conservative, explicit timing rule protects against fake alpha.
- **From.** OpenBB `ratelimit.py`, `company_filings.py` (`acceptanceDateTime`); Equibles (the after-17:30 next-business-day rule, accession as the durable key); hedgefundwatcher `sec_base.py` (UA, Retry-After).
- **Where.** L1, new `quantfund/data/adapters/sec.py` (optional extra `sec`, using `requests` only). New SPEC-01 §01.8.
- **Interface.**
  ```python
  class EdgarClient:
      def __init__(self, user_agent: str, max_rps: float = 8.0, cache_dir: Path | None = None): ...
      def submissions(self, cik: str) -> dict            # data.sec.gov/submissions/CIK##########.json
      def company_facts(self, cik: str) -> dict          # data.sec.gov/api/xbrl/companyfacts/...
      def filing_index(self, cik: str, accession: str) -> dict
  def filing_available_at(acceptance: pd.Timestamp | None, filing_date: date,
                          cal: ExchangeCalendar, lag: pd.Timedelta = pd.Timedelta(0)) -> pd.Timestamp:
      """acceptance (ET) known -> acceptance + lag, then the decision point is the next session close >= that time.
         acceptance unknown -> filing_date 17:30 ET + 1 business day (conservative)."""
  ```
  Rule: a signal using the filing can first be **decided at the close of the first session whose close is at or after `available_at`**, and is traded at the next open, consistent with C2 and C3. A pre-market 8:00 ET acceptance is usable at that day's close. A 16:05 ET acceptance waits for the next day's close.
- **Acceptance criteria.**
  - With UA unset, the client refuses to run.
  - The limiter never exceeds `max_rps` (measured with a fake clock).
  - On 429 it backs off using `Retry-After`.
  - Table-driven tests for `filing_available_at`: 08:00 ET acceptance → same-day close; 16:05 → next close; 17:45 Friday → Monday close; missing acceptance → filing date + 1 business day.
  - All HTTP calls in unit tests are replayed from fixtures.
- **Effort.** M. **Dependencies.** Exchange calendar (we have `core.calendar`). **Risks.**
  - EDGAR schema changes; mitigate with P8 canaries.
  - Fair-access blocking if misconfigured.
  - The user's real contact must go in the UA; keep it in env config, never in code.

### P4. XBRL fundamentals into C5 with standalone-quarter derivation, all PIT
- **Rationale.** Value, quality and accruals factors need fundamentals. Free XBRL company facts carry `filed`, `accn`, `fy`, `fp`, `form` and `frame` for every vintage. Joining `accn` to acceptance time (P3) gives exact knowledge times. Deriving Q4 and TTM *within each as-of snapshot* avoids mixing a restated FY with an unrestated 9M figure.
- **From.** Equibles `FinancialFact` (the key) and `FinancialFactSourcePriority`; OpenBB `frames.py::_derive_standalone_quarters` (the derivation) but **not** `_dedup_latest_filed`; fonrex `sec_check.py` (cross-check tolerance).
- **Where.** L1 `quantfund/data/fundamentals.py` produces a FactTable. L2 `features/fundamental.py` adds TTM, YoY and per-share features using split-adjusted shares *as of t*.
- **Interface.**
  ```python
  def facts_from_companyfacts(raw: dict, cik_to_entity: Callable[[str, date], str],
                              acceptance: Mapping[str, pd.Timestamp]) -> FactTable
  def standalone_quarters(ft: FactTable, t: pd.Timestamp, field: str) -> pd.DataFrame  # uses ft.as_of(t) only
  def ttm(ft: FactTable, field: str, dates: pd.DatetimeIndex) -> pd.DataFrame            # date x entity
  ```
- **Acceptance criteria.**
  - On a fixture with an original 10-K and a 10-K/A restatement, `ttm` at dates between the two filings uses the original.
  - Q4 = FY − 9M exactly, and is emitted only when both are available at t.
  - No `ttm` value is non-NaN before the first `available_at` of its inputs.
  - A spot cross-check against the filing HTML for 5 fixture companies agrees within 1%.
- **Effort.** L. **Dependencies.** P1, P3, P7. **Risks.**
  - Concept heterogeneity (Revenues vs RevenueFromContractWithCustomer...): start with a small curated concept map and log unmapped concepts.
  - The company-facts API itself may drop superseded facts. To verify full vintage history, also archive per-filing XBRL instances.

### P5. Insider (Form 4) signal source with correct semantics
- **Rationale.** Open-market insider *purchases*, especially clustered and not under a 10b5-1 plan, are among the better-documented equity anomalies. Most transactions, however, are compensation mechanics (awards, exercises, tax withholding). Mixing them in adds noise. Using signature or transaction date as knowledge time adds fake alpha, because Form 4 is due within two business days and the price often moves in between.
- **From.** Equibles `InsiderTransaction` (codes, `IsRule10b5One`, raw vs repaired price, amendment supersession, parser version) and the tool descriptions; OpenBB `form4.py` (as the counter-example: signature date as filing date).
- **Where.** L1 parser → C5 (`field="form4:*"`). L3 new strategy `signals/insider.py` registered in the strategy registry, going through IC triage (SPEC-03) like any other.
- **Interface.**
  ```python
  INSIDER_COLUMNS = FACT_COLUMNS | {"owner_cik": str, "owner_role": str, "code": str,  # P,S,A,M,F,G...
      "acq_disp": str, "shares": float, "price_reported": float, "price": float,
      "price_repaired": bool, "is_10b5_1": "bool|NA", "is_amendment": bool, "supersedes": "str|None"}
  def insider_net_buy_score(ft: FactTable, dates, window=pd.Timedelta("90D"),
                            codes=("P",), exclude_10b5_1=True, min_insiders=2) -> pd.DataFrame
  ```
  Use the count of distinct buying insiders and dollar purchases scaled by ADV, cross-sectionally ranked.
- **Acceptance criteria.**
  - `available_at` is derived from acceptance (P3), never from signature or transaction date (a test asserts `available_at >= acceptance`).
  - Amendments create new rows and do not delete; `latest` resolves to the amendment only after its own `available_at`.
  - The price-repair rule fires only when `reported/shares` falls within the day's [low, high], and the raw value is preserved.
  - Code `A`/`M`/`F` rows contribute zero to the score.
  - The signal passes the IC → purged-CV → DSR pipeline before registry promotion, or is recorded as a negative result in the ledger.
- **Effort.** M. **Dependencies.** P1, P3, P7. **Risks.** Decay and crowding (the signal is widely known); small breadth in large caps; issuer-vs-security CIK mapping errors.

### P6. 13F holdings as a slow alternative signal (crowding and breadth, not copy-trading)
- **Rationale.** 13F data arrives up to 45 days after quarter end, so position *levels* are stale. Information that persists longer is more promising and is a risk input as much as an alpha input: crowding (overlap across many managers, which raises the risk of deleveraging cascades), changes in ownership breadth, and concentration. Correct timing (acceptance, not period end) is non-negotiable. Using `period_ending` alone leaks about 45 days.
- **From.** hedgefundwatcher (position key including putCall and PRN); hedgefund13ftracker (unit heuristic, form-label variants, deadline calendar); Equibles (13D/G discriminator, amendments as distinct accessions); OpenBB `form_13FHR.py` (missing filing date, as the counter-example).
- **Where.** L1 parser → C5 (`field="13f:shares"`, `period_end=quarter end`, `available_at=acceptance`). L3 `signals/ownership.py` for breadth change. L5 risk: a crowding exposure in the risk report and limits.
- **Interface.**
  ```python
  HOLDING_KEY = ("filer_cik", "cusip", "put_call", "sh_prn")
  def parse_13f_infotable(xml: bytes, filing_meta: FilingMeta) -> FactTable  # applies $-thousand fix-up, flags it
  def ownership_breadth(ft: FactTable, dates, universe_filers) -> pd.DataFrame  # #filers holding, as known at t
  def crowding_score(ft: FactTable, dates, top_n_filers=200) -> pd.DataFrame
  ```
- **Acceptance criteria.**
  - Holdings are never visible before acceptance (test with a filing at quarter end + 44 days).
  - Put and call rows are distinct from the SH row of the same CUSIP.
  - A fixture filing in $ thousands is detected and flagged.
  - 13F-HR/A "restatement" vs "new holdings" amendment types are handled per the filing's amendment type.
  - CUSIP→entity mapping is PIT (P7).
- **Effort.** M–L. **Dependencies.** P1, P3, P7. **Risks.**
  - Survivorship in the filer universe (choose the filers *as of* each quarter).
  - Confidential-treatment omissions.
  - Weak standalone alpha; treat the outcome as a hypothesis for the ledger, not a planned return.

### P7. PIT security master (symbol ↔ CIK ↔ CUSIP ↔ ticker, with validity intervals)
- **Rationale.** Every join in P4–P6 goes through identifiers that change: tickers are reused, CUSIPs change on corporate actions, and companies delist. Using today's mapping (as hedgefund13ftracker does with OpenFIGI, and as Equibles does with its ticker resolve) attaches history to the wrong entity or drops dead firms. That is survivorship bias, worth several percentage points a year in fake return according to our own D-principles.
- **From.** fonrex (one ISIN with many listings; the price key is the listing); funds_fraud_alert (current registry vs historical data); hedgefund13ftracker (counter-example).
- **Where.** L1 `quantfund/data/secmaster.py`, used by `universe.py` and all adapters. New SPEC-01 §01.9.
- **Interface.**
  ```python
  SECMASTER = {"entity": str, "id_type": str,  # ticker|cik|cusip|isin|figi
               "id_value": str, "valid_from": date, "valid_to": "date|None", "source": str}
  class SecurityMaster:
      def resolve(self, id_type: str, id_value: str, on: date) -> str | None
      def ids(self, entity: str, id_type: str, on: date) -> list[str]
  ```
- **Acceptance criteria.**
  - A reused ticker resolves to different entities on either side of its reassignment date.
  - `resolve` on a date outside all intervals returns None rather than the nearest match.
  - Intervals for one `(id_type, id_value)` never overlap (validator).
- **Effort.** M. **Dependencies.** None. **Risks.** Free sources for historical CUSIPs are incomplete. Record coverage gaps explicitly rather than guess.

### P8. Multi-source consensus and canary checks in validation and preflight
- **Rationale.** One bad print (a 100× pence/pound error, a stale feed, a vendor schema change) can drive a large wrong trade before risk limits notice. Comparing two independent sources catches errors that single-source rules (OHLC consistency, outliers) cannot, such as plausible but wrong values. Canaries catch silent vendor changes the day they happen.
- **From.** fonrex `validation_layer.py` (median consensus, unit normalisation first), `canary_catalog.py`, `sec_check.py`; hedgefund13ftracker (implied-price unit check).
- **Where.** L1 `validate.py` gets new checks. L7 `live/preflight` runs the canary step and fails closed on ERROR.
- **Interface.**
  ```python
  def cross_source_check(primary: Panel, secondary: Panel, fields=("close",), rel_tol=0.005,
                         min_sources=2) -> list[Issue]       # check="source_disagreement"
  def unit_scale_check(panel: Panel, ks=(100, 1000)) -> list[Issue]   # ratio to trailing median ~ k → ERROR "unit_scale"
  CANARIES: dict[str, dict[str, tuple[float, float]]]   # symbol -> field -> (lo, hi), reviewed quarterly
  def canary_check(adapter, canaries, asof) -> list[Issue]
  ```
  Use a tight tolerance for prices (0.5%, not fonrex's 50%) and a looser one for fundamentals (1%).
- **Acceptance criteria.**
  - A planted 100× scale error on one day for one symbol raises `unit_scale` ERROR.
  - A planted 2% close mismatch raises `source_disagreement` WARN, and above `err_tol` it is an ERROR.
  - Live preflight aborts when a canary is out of range.
  - On clean synthetic data with two independent noise-free copies, no issues fire.
- **Effort.** S–M. **Dependencies.** A second price source (even yfinance plus CSV vendor data). **Risks.**
  - Correlated sources (many free sources resell the same feed) give false comfort; record source lineage.
  - Corporate-action timing differences between vendors produce spurious disagreements; compare raw close on non-event days.

### P9. Mutation-certified validators and PIT guards
- **Rationale.** A validator that never fires is indistinguishable from a passing one. The cheapest protection against look-ahead and data bugs is proof that each guard catches its defect *for the right reason*. This raises our confidence in every backtest number at nearly zero runtime cost.
- **From.** openbb-workspace-bench (twelve archetypes, attributable issue codes, release blocked on survivors); tparquet (mutation testing per package); funds_fraud_alert (injection eval with recall and FPR).
- **Where.** `tests/` plus `research/forensics`. New SPEC-03 or SPEC-01 appendix "Defect archetypes".
- **Interface.**
  ```python
  DEFECTS: dict[str, Callable[[Panel | FactTable, np.random.Generator], tuple[object, str]]] = {
    "shift_available_at_back_1d": ..., "duplicate_bar": ..., "unadjusted_split": ...,
    "scale_x100": ..., "stale_run": ..., "restatement_overwrite": ..., "future_fact_leak": ...,
    "survivor_only_universe": ..., "putcall_merged": ...,
  }   # each returns (mutated, expected_issue_code)
  def certify(validator, clean, defects=DEFECTS, seeds=range(20)) -> CertReport  # recall, wrong-reason, clean-FP
  ```
- **Acceptance criteria.**
  - The clean synthetic panel produces zero ERROR.
  - Every defect is caught in at least 95% of seeds, with the *expected* check name.
  - A wrong-reason detection counts as a failure.
  - CI fails on any surviving archetype.
  - The planted-alpha backtest with `shift_available_at_back_1d` must show the inflated Sharpe *and* be blocked by `zero_lag`/PIT checks.
- **Effort.** S. **Dependencies.** Existing synthetic generator. **Risks.** Defects too easy to catch can give false assurance. Include subtle ones (a 1-day shift, a 1% restatement).

### P10. Raw-preserving repairs and corporate actions as events
- **Rationale.** Repairs (unit fixes, fat-finger price repair, split adjustments) are hypotheses about the data. Overwriting raw values makes them irreversible and hides when they were known. A back-adjusted price series fetched today embeds splits and dividends announced later. That is harmless for returns, but `adj_factor` and per-share fundamentals at time t must use only actions known by t.
- **From.** Equibles (`ReportedPricePerShare` vs `PricePerShare`, `PriceWasRepaired`, `ParserVersion`); efinance (the forward-adjust counter-example); OpenBB's split-ratio provider fields.
- **Where.** L1: Panel gets an optional `repair_flags` column and a `repairs` log dataset in the store. Corporate actions become C5 rows (`field="ca:split"|"ca:dividend"`, `event_time=ex_date`, `available_at=announcement`). Amend SPEC-01 §01.1 and §01.6.
- **Interface.**
  ```python
  @dataclass(frozen=True) class Repair: dataset: str; key: tuple; field: str; raw: float; repaired: float; rule: str; rule_version: int; applied_at: pd.Timestamp
  def adj_factor_asof(ca: FactTable, t: pd.Timestamp, dates, symbols) -> pd.DataFrame
  ```
- **Acceptance criteria.**
  - Every repaired cell has exactly one `Repair` record, and reverting all repairs reproduces raw input bit for bit.
  - `adj_factor_asof(t)` before a split's announcement equals the pre-split factor.
  - Returns computed from raw prices plus CA events equal returns from vendor `adj_close` within 1e-8 on fixtures.
- **Effort.** M. **Dependencies.** P1. **Risks.** Free CA announcement dates are scarce. Fall back to ex-date minus a conservative lag and label it.

### P11. Read-only, PIT-enforcing MCP tool server for the future agent layer
- **Rationale.** Agents (SPEC-04 agent-signal gate) will need data. If they query a "now" API, their proposals in backtests carry look-ahead that is impossible to audit afterwards. A thin MCP façade over *our* store, with `as_of` **required** and enforced server side, with read-only tools and schema-validated outputs, makes agent research reproducible and prevents look-ahead by construction. Discovery and allowlists keep the token cost bounded.
- **From.** OpenBB `mcp_server` (discovery tools, category allowlist, localhost bind, token auth); Equibles (ReadOnly tools, clamped limits, semantic descriptions); financial-services (tiered reader/critic/resolver isolation, schema-capped outputs); labs (constraints filter before ranking).
- **Where.** New optional package `quantfund/agents/mcp_server.py` (extra `agents`), above L3, importing only L1 read APIs. New SPEC-08 "Agent tool layer".
- **Interface.**
  ```python
  # every tool: as_of is mandatory; server clamps as_of <= session.max_as_of (the backtest clock)
  def get_prices(symbols: list[str], start: date, end: date, as_of: datetime) -> Table
  def get_facts(entity: str, fields: list[str], as_of: datetime) -> Table
  def get_insider_activity(entity: str, as_of: datetime, codes: list[str] = ["P","S"]) -> Table
  def search_tools(query: str) -> list[ToolSpec]
  # response envelope: {"as_of": ..., "dataset_version": ..., "rows": [...], "truncated": bool}
  ```
- **Acceptance criteria.**
  - A property test over all tools: no returned row has `available_at > as_of`.
  - A request with `as_of` beyond the session clock is clamped and logged.
  - Write operations do not exist.
  - Each response carries the store version hash, so an agent session can be replayed exactly.
  - Output is capped at N rows and validated against the schema.
- **Effort.** M. **Dependencies.** P1, the `mcp` SDK (optional extra). **Risks.**
  - Agents can still leak future knowledge through LLM pretraining (a model "knows" 2020 happened). The tool layer cannot fix that. Keep the SPEC-04 gate and evaluate on post-cutoff periods.
  - Prompt injection via filing text: apply financial-services tiering whenever free text is returned.

### P12. Per-series observation "cut" metadata driving `available_at`
- **Rationale.** "Close + 15 min" is right for US equities and wrong for ETFs on foreign underlyings, FX fixings, macro releases, or EU listings. A wrong knowledge time in either direction biases backtests: too early is look-ahead, too late leaves edge on the table. Declaring the cut per series in config makes the assumption explicit and testable.
- **From.** findatapy `conf/time_series_tickers_list.csv` (the `cut` column, `local-close`); fonrex (session-date convention per listing).
- **Where.** L1 adapters and `core/calendar`. SPEC-01 §01.6 table.
- **Interface.** `SeriesSpec(symbol, vendor_symbol, vendor, calendar="XNYS", cut="16:00 America/New_York", publish_lag="15min")`. `_finish(df, spec)` computes `available_at = session_close(date, calendar, cut) + publish_lag`.
- **Acceptance criteria.**
  - Two symbols with different calendars get different `available_at` values for the same date.
  - The `zero_lag` validator passes, and if `publish_lag` is set to a negative value the validator fires.
- **Effort.** S. **Dependencies.** Calendar support for the non-US exchanges in scope. **Risks.** Config sprawl. Default to the US equity spec and require overrides only for exceptions.

### P13. Smoothing and staleness diagnostics on data and strategy returns, with FDR
- **Rationale.** Positively autocorrelated returns understate volatility and overstate Sharpe by roughly a factor of √((1+ρ)/(1−ρ)) for AR(1)-like smoothing. They come from stale prices in illiquid names or from marking problems. Detecting them on our input data (per symbol) and our backtest P&L (per strategy) protects risk estimates. Running the tests across many series requires multiple-testing control, which funds_fraud_alert lacks and we already have (FDR).
- **From.** funds_fraud_alert `valuation_smoothing.py` (AC(1), stale runs, vol ratio, kurtosis) and `window_dressing.py` (month-end effects); the evaluation pattern in `evals/`.
- **Where.** L1 `validate.py` gets a `smoothing_suspect` WARN per symbol. Research forensics reports a smoothing-adjusted Sharpe (Lo 2002-style autocorrelation correction) next to PSR/DSR.
- **Interface.**
  ```python
  def smoothing_scan(returns: pd.DataFrame, max_lag=3, fdr_q=0.05) -> pd.DataFrame  # Ljung-Box p, BH-adjusted
  def autocorr_adjusted_sharpe(r: pd.Series, q: int = 5) -> float
  def month_end_effect(r: pd.Series) -> dict   # mean(last 2 sessions) - mean(mid-month), t-stat
  ```
- **Acceptance criteria.**
  - On synthetic data with 3 of 100 series smoothed (MA(2) marks), recall is at least 0.9 at q = 0.05, and the FDR on clean series stays at or below the nominal level across 50 seeds.
  - The adjusted Sharpe equals the raw Sharpe within tolerance on i.i.d. returns.
- **Effort.** S. **Dependencies.** Existing FDR utilities. **Risks.** Genuine momentum or trend in returns also produces autocorrelation; this is a diagnostic, not an automatic exclusion.

### P14. Store layout tuned for future intraday and tick data (standard Parquet only)
- **Rationale.** When tick or trade data arrives, storage and scan cost will scale. tparquet's own benchmark shows tuned *standard* encodings capture about half the available gain with zero lock-in, and DuckDB, pyarrow and polars read them natively.
- **From.** tparquet `README.md` (benchmark), `docs/STORAGE-TIER.md`.
- **Where.** L1 `store.py` gets a write option. SPEC-01 §01.3 note.
- **Interface.** `ParquetStore.write(name, df, meta, layout=Layout(sort_by=("symbol","ts"), partition_by=("date",), row_group_rows=1_000_000, encodings={"ts":"DELTA_BINARY_PACKED","price":"BYTE_STREAM_SPLIT"}, price_as_int_ticks=None))`.
- **Acceptance criteria.**
  - Round-trip equality.
  - A synthetic 10M-trade file is at least 25% smaller than default ZSTD and readable by DuckDB `read_parquet` without plugins.
  - With `price_as_int_ticks`, the round trip is exact (integer ticks × tick size).
- **Effort.** S. **Dependencies.** A pyarrow version that supports column encodings. **Risks.** Premature optimisation; implement only when intraday data is in scope.

### P15. `SUBMIT_UNKNOWN` order state with reconcile-before-resubmit
- **Rationale.** A timeout after submit is ambiguous: the order may or may not be live. Blind retries can double positions. Our deterministic `client_order_id` helps only if the broker deduplicates. An explicit unknown state plus mandatory reconciliation closes the gap and matters as soon as a real broker adapter exists.
- **From.** design-data-infra-for-agents-labs Lab 2 (`UNKNOWN_OUTCOME`, reconciliation before replay, durable intent before action).
- **Where.** L6 `execution/oms.py` (`OrderState`, `TRANSITIONS`). SPEC-06.
- **Interface.** Add `OrderState.SUBMIT_UNKNOWN`. Transitions: `SUBMITTED → SUBMIT_UNKNOWN` on timeout; `SUBMIT_UNKNOWN → {ACKNOWLEDGED, PARTIALLY_FILLED, FILLED, REJECTED, CANCELED}` only via `reconcile(broker.open_orders(), broker.executions())`. `resubmit()` raises when the state is `SUBMIT_UNKNOWN`.
- **Acceptance criteria.**
  - A paper broker that drops the ack but fills the order produces exactly one position after reconcile, never two.
  - The kill switch latches if any order stays in `SUBMIT_UNKNOWN` longer than N seconds.
- **Effort.** S. **Dependencies.** None. **Risks.** Minimal.

**Suggested order of work:** P9 and P12 (cheap, protect what exists) → P1, P2, P7 (foundations) → P3, P8, P10 → P5, P4, P6 (signals) → P11 (agent layer) → P15 when a broker adapter lands → P13 and P14 opportunistically.

---

## 5. Do NOT adopt

| Item | Reason |
|---|---|
| OpenBB (or Equibles, fonrex) as a **runtime dependency of core** | Large dependency surface. They are "now" APIs without PIT guarantees (`_dedup_latest_filed`, no `as_of`). Copy patterns behind our own adapters instead. |
| OpenBB's "latest filed wins" fundamentals (`frames.py::_dedup_latest_filed`) | Restatement look-ahead in any backtest. |
| Signature date, transaction date or period end as `available_at` (OpenBB `form4.py:242`, OpenBB `form_13FHR` period_ending, hedgefund13ftracker sorting by period) | Leaks 1–2 days for Form 4 and up to about 45 days for 13F. |
| Today's CUSIP/ticker mapping for historical joins (OpenFIGI lookups in hedgefund13ftracker, Equibles ticker resolve) | Survivorship and mis-attribution. Use the PIT security master (P7). |
| Aggregating 13F rows by CUSIP alone (hedgefund13ftracker) | Merges puts and calls with shares and can invert the economic exposure. |
| Discarding amendments or pruning history (hedgefund13ftracker `prune_old_filings`, skipping 13F-HR/A; Equibles replacing Form 4 rows) | Destroys the vintage record that PIT needs. |
| Back-adjusted or forward-adjusted prices as stored truth (efinance `fqt=1`, vendor `adj_close` as the only stored price) | History changes on every corporate action, so results are not reproducible. Store raw prices plus CA events (P10). |
| efinance in any form | `verify=False`, global `sys.excepthook` hijack for advertising, terms prohibit commercial use. |
| Scraping retail websites for fundamentals (fonrex providers: Boursorama, Zonebourse, MSN, ...) | Fragile, likely against ToS, unclear licensing; unfit for production signals. |
| fonrex's 50% consensus threshold as is | Far too loose for prices. With two sources the median cannot arbitrate. Use per-field tight tolerances and require at least 3 sources to *reject* a value. |
| Benford's-law tests and fixed AC thresholds run per entity at α = 0.05 (funds_fraud_alert) | Guaranteed false positives at universe scale; Benford's preconditions are rarely met by market data. Use FDR-controlled tests (P13). |
| Copy-trading 13F "new bets" or curated 13F narratives (hedgefundwatcher alerts, Hedgefund13f) | 45-day-stale, long-only, partial snapshots. The narrative data is unverifiable and partly impossible ("4x levered" from a 13F). |
| Hosted third-party MCP endpoints as a data source for signals (stock-market-mcp-server / mcp.equibles.com, Kensho/LSEG MCPs for research data) | No PIT, no versioning, rate-limited free tiers, vendor lock-in, and sends our query patterns off-box. Acceptable later for human analyst workflows only. |
| tparquet / PCODEC now | Readers need forked libraries; there is no benefit at daily-bar scale; tuned standard Parquet gets about half the gain (P14). |
| LLM-extracted KPIs or guidance as features without vintages (Equibles Cloud upsell) | Non-reproducible extraction and an unknown knowledge time. |

---

**Gaps noted:** the solution `.py` files and tests for design-data-infra-for-agents-labs are missing from the clone. Equibles was reviewed via its C# models, MCP tools and docs, not run. No claim here about EDGAR endpoint behaviour was verified live; the P3 rules are designed to be conservative where timing is uncertain.
