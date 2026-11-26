# Group A — LLM / multi-agent trading systems

Scope: 12 repos (agent-hedgefund, ai-hedge-fund, ai-hedge-fund1, AI-Trader, AutoHedge, TradingAgents, Vibe-Trading, multi-agent-hedgefund, HedgeFund-AgentsOrch, vn-stock-ai-hedgefund, IBKR-AIHedge, daily_stock_analysis). All were read statically from shallow clones and none were executed. File paths are relative to each repo root. The lens is our principle A1 ("agents propose, deterministic core disposes") and the SPEC-04 §04.6 gate (`signals.agent_gate`), which currently checks universe membership, presence of evidence, model training cutoff, conviction and future dating.

**Bottom line.** Most of this group is LLM theatre: personas debate, a "risk manager" LLM writes prose, and a regex pulls BUY/SELL out of the text. Four repos have real engineering we can learn from:

- **ai-hedge-fund (v2 rebuild)** treats an LLM as just another alpha model behind a typed `Signal`. It runs a filing-date-PIT snapshot and a content-hash prompt cache.
- **Vibe-Trading** has fail-closed live-order mandate enforcement, a numeric grounding gate, a training-cutoff warning on run cards, and mandatory random-control baselines.
- **daily_stock_analysis** has a one-way risk-override ratchet with validated transitions, market-phase and partial-bar guardrails, and forward-outcome scoring of decision signals.
- **TradingAgents** has a structured-output schema design, a deterministic "verified data snapshot" for the analyst, and look-ahead-safe news windows. Its reflection memory leaks future returns.

None of them has a credible PIT/contamination methodology for evaluating the LLM itself. Vibe-Trading only warns. Our gate's hard `as_of > model_cutoff` rule is already ahead of every repo here.

---

## 1. Group summary

| Repo | What it is | Quality (1-5) | Verdict | Best idea in one line |
|---|---|---|---|---|
| Vibe-Trading | Large agent research and trading platform: LLM-generated strategy code, factor zoo, multi-market backtest engines, swarm presets, live broker gate | 4 | **Adopt ideas** | Fail-closed mandate gate: structural breach → DENY, quantitative breach → PAUSE for re-auth; an out-of-band HALT file the LLM cannot bypass |
| ai-hedge-fund (virattt, v2 `hedge_fund/`) | Rebuild of the famous persona fund: `AlphaModel → Signal → blend → clamp → sim broker → CycleRecord` | 4 | **Adopt ideas** | Content-hashed, date-free PIT snapshot as the LLM input. Cache = audit record = cost control; abstain ≠ neutral |
| daily_stock_analysis | Chinese and multi-market daily LLM stock-report bot with multi-agent pipeline, signal outcome tracking and notifications | 3.5 | **Adopt ideas** | Risk agent may only *downgrade* (BUY→HOLD/SELL, HOLD→SELL), enforced by a transition validator |
| TradingAgents (Tauric) | LangGraph firm simulation: 4 analysts → bull/bear debate → research manager → trader → 3-way risk debate → PM | 3 | **Reference only** (a few ideas) | Deterministic market-data verification snapshot the LLM must treat as ground truth for any number it cites |
| multi-agent-hedgefund ("Aegis Flux") | Ollama-local LangGraph analysis with debate-to-consensus and a HITL CLI | 2.5 | Reference only | Typed `ReviewTrigger` taxonomy (low confidence, conflict, large position, data quality, always-review SELL) |
| AI-Trader (HKUDS) | Social "agent-native" paper-trading and copy-trading platform with a research data export | 2 | Reference only | Server-side price guard (client-submitted price ignored) and a falsifiable prediction record (`horizon_end_at`, `invalid_if`) |
| agent-hedgefund | Agentuity chat agent: query router → TA/sentiment → rule risk score → LLM PM | 2 | Skip | Position size from a capped deterministic score (1–15%), not from the LLM |
| vn-stock-ai-hedgefund | Agno port of the TradingAgents flow to Vietnamese equities, with a toy backtester | 1.5 | Skip | None beyond TradingAgents |
| HedgeFund-AgentsOrch | LangGraph supervisor-router over 3 ReAct analysts, Brazilian BRAPI data | 1.5 | Skip | Supervisor routes only to the analysts a query needs, which cuts token cost |
| IBKR-AIHedge | Glue from virattt v1 agents to IBKR market orders | 1 | Skip | Anti-pattern: LLM `quantity` sent straight to MKT orders |
| AutoHedge (swarms) | Director/Quant/Risk/Execution LLM chain, Solana execution | 1 | Skip | None; the "risk" is a prompt |
| ai-hedge-fund1 (undervalued.ai) | README plus a performance PNG for a proprietary fund | 1 | Skip | Not inspectable; +40.3% vs +15.8% claim is unverifiable |

---

## 2. Per-repo analysis

### 2.1 Vibe-Trading (HKUDS) — quality 4

**Purpose.** A "personal trading agent". An LLM agent loop uses tools to load data, write `SignalEngine` strategy code, backtest it in per-market engines, run factor benches, and optionally trade live through broker MCP tools. It also ships about 30 YAML swarm presets (investment committee, risk committee, and so on), a hypothesis registry, a research lab with replayable evaluation cases, and a large test suite (about 1,000 test files).

**Architecture.**
- `agent/src/agent`: the loop, context budget and compaction.
- `agent/src/swarm`: multi-agent runtime and YAML presets.
- `agent/backtest`: engines per market, metrics, validation, run cards, frozen inputs.
- `agent/src/factors`: alpha101, gtja191 and qlib158 zoos, benches, a data-availability contract.
- `agent/src/live`: mandate, enforcement, order guard, halt, audit.
- `agent/evals`: the grounding gate and the harness verifier.

**Best ideas, with evidence.**

1. **Fail-closed live-order gate with a mandate the agent cannot edit** (`agent/src/live/order_guard.py`, `enforcement.py`, `mandate/model.py`). Every order-placing tool call runs a fixed sequence before any broker call:
   1. Load the mandate. An unknown schema version means DENY.
   2. Check consent expiry. Expired means DENY and route to re-auth.
   3. Check the HALT sentinel.
   4. Check account binding.
   5. Parse the order intent. Unparseable means DENY.
   6. Read positions.
   7. Run `check_mandate`.

   `check_mandate` runs in a fixed order: exclude-list → instrument → asset class → single-order notional → total exposure → leverage → daily count → funding. Breaches are classified. *Structural* breaches (universe, instrument) are DENIED outright. *Quantitative* breaches PAUSE for human re-authorisation. When an order is sized in shares, the gate enforces the **larger of** the stated notional and `qty × live quote`, and denies if no quote exists. The daily trade counter increments only on a confirmed non-error broker response. Live orders are marked non-repeatable, so there are no silent retries. `HardCaps` fields include `account_funding_usd`, `max_order_notional_usd`, `max_total_exposure_usd`, `max_leverage` and `max_trades_per_day`. The model also has a universe constraint with min market cap and ADV, and a `ConsentMeta` with `consent_token_sha256` and `expires_at`.
2. **Out-of-band kill switch** (`agent/src/live/halt.py`). The halt is the *existence* of a file, `<runtime>/live/HALT`, with optional per-broker files. A malformed payload still counts as tripped. It works even if the agent loop is wedged or the event bus is down.
3. **Training-cutoff provenance on every run card** (`agent/backtest/run_card.py` ~L120–165). If the model's cutoff is unknown, the card says results may reflect memory. If the backtest ends before the cutoff, it warns explicitly. The strict factor bench (`agent/src/factors/bench_runner_strict.py`) accepts `training_cutoff` and requires test observations to come after it.
4. **Mandatory random control in factor benches** (`bench_runner_strict.py`). `random_control` is keyword-only with no default, so the caller must decide explicitly. Each alpha is compared against N row-shuffled controls from the same universe. Results are bucketed as `confirmed_alive`, `train_only`, `reversed_strict` or `noise`. There is an optional Harvey–Liu–Zhu threshold of t = 3.5, and h > 1 horizons use non-overlapping sampling so the t-stats stay honest.
5. **Numeric grounding gate** (`agent/evals/grounding/*`). The model must declare each measurement-shaped number in a figures block (`value | role | note | ref`). Each figure is then matched against evidence harvested from tool results by field name, never by prose, within tight tolerances (`rel_tol 1e-9`). Unsourced symbols and malformed declarations are named findings (`figures_checks.py`). Checks are registered with name, phase and order (`registry.py`).
6. **Hash-verified frozen inputs** (`agent/backtest/frozen.py`). Each snapshot entry carries a sha256, and a changed or missing input is refused. **Signal-timing AST check** (`agent/backtest/signal_timing.py`). The engine already shifts signals one bar (next-bar-open semantics, `engines/base.py` ~L255). The checker parses LLM-written strategy source and flags an extra `.shift()` forwarded to the outputs, which would be a double delay.
7. **Harness verifier** (`agent/evals/harness/README.md`). This is a deterministic, read-only re-check of a saved run (`trace.jsonl`, `run_manifest.json`, `llm_usage.json`). Verdicts are PASS, FAIL, NOT_EVALUABLE or INVALID_ARTIFACT, and missing instrumentation is never treated as success.
8. **Data-availability contract** (`agent/src/factors/data_availability.py`). Each field gets a status of verified, assumed, unknown or failed, plus market context (calendar, timezone).

**Red flags.**
- The scale (3,472 files, a dozen market engines, crypto perps, an Electron app) means most of it is breadth.
- The swarm presets are prompt-only personas (`swarm/presets/investment_committee.yaml`) whose "every point must be data-backed" instruction is a request, not a check.
- The strategy is LLM-written Python. The AST checker is explicitly "bounded, not a proof".
- README badges and star-ranking claims are marketing.
- The cutoff handling *warns* rather than blocks.

### 2.2 ai-hedge-fund (virattt, v2 `hedge_fund/`) — quality 4

**Purpose.** A rebuild of the viral persona fund into a "fund as a persistent object". The fund is a mandate YAML containing strategies (pods). Each pod is a blend of alpha models: quant (PEAD) or LLM personas (Buffett, Munger, Graham, Lynch, Druckenmiller). One `run_cycle` serves both one-shot runs and backtests.

**Architecture.** `data/` (protocol plus Financial Datasets client and disk cache) → `features/snapshot.py` → `signals/` (`AlphaModel`, `LLMAgent`, personas, `pead.py`) → `portfolio/construction.py` → `risk/limits.py` → `pipeline/execution.py` → `brokers/sim.py` → `CycleRecord` (`pipeline/models.py`). `event_study/` computes market-model CARs.

**Best ideas.**

1. **LLM = AlphaModel; views are separate from positions** (`signals/base.py`). Personas emit `Signal(value ∈ [-1, 1], reasoning)`, computed as `sign × confidence/100` (`signals/llm_agent.py`). That is the same mapping as our `AgentSignal → score`. Sizing, timing and holding live downstream.
2. **Explicit failure contract** (`signals/llm_agent.py` docstring). Data-layer errors propagate, failing loudly, because a broken snapshot must never silently become a neutral view. LLM call or parse failures *abstain* (`metadata.abstained=True`).
3. **Abstain ≠ neutral in blending** (`portfolio/construction.py`). Abstentions are excluded from both numerator and denominator of the weighted mean. A real 0.0 vote dilutes. Market-neutral mode demeans, then normalises to `gross_target`. A tolerance of 1e-9 guards against normalising noise into a full book.
4. **PIT snapshot keyed by content hash** (`features/snapshot.py`, `data/client.py` ~L107). Fundamentals are filtered on `filing_date_lte`, not `report_period`, and rows without a filing date are excluded. Market cap comes deliberately from the latest *filed* row, because the company-facts value is latest-only, which is look-ahead. Derived aggregates (ROE average, margin trend, BVPS CAGR) are computed in Python so the LLM does no arithmetic. `render()` and `content_hash` exclude `as_of`. Two dates between filings therefore produce identical prompts, which gives a cache hit and $0 cost. A side benefit is that the model cannot anchor on a calendar date. `MIN_PERIODS=4` raises `InsufficientData`, which leads to an abstain.
5. **Prompt cache = persistence record = debug trail** (`llm/cache.py`). One JSON file per `(agent, model, system, user)` hash, holding the exact prompt and response. Raw responses that fail to parse are kept.
6. **Clamp with an audit trail; never redistribute** (`risk/limits.py`). The per-name cap comes first, then proportional gross scaling, which can never re-violate the per-name cap. Each firing produces a `ClampEvent(limit, ticker, before, after)`. Removed exposure goes to cash, because redistribution would let risk *increase* positions.
7. **`CycleRecord`** captures, for each tick, the spec copy, universe, marks, skips with reasons, every thesis, pre- and post-risk weights, clamps, orders and fills.
8. **Event study hygiene** (`event_study/engine.py`). The estimation window [-250, -11] has a 10-day buffer. A "retrospective" filter drops rows where `filing_date − report_period > 45d`, for example Q4 data parsed out of a Q1 8-K.

**Red flags.**
- **No LLM contamination control.** Backtesting the Buffett persona over 2024 with a model trained through 2025 measures memory, and nothing warns about it. The ticker and company name are in the prompt, so the model can recall outcomes.
- Fills happen at the *same* close used for the decision (`pipeline/run_cycle.py::_mark_prices`, `brokers/sim.py`). The sim broker has zero costs and zero slippage by declaration.
- The per-model harness (`backtesting/engine.py`) uses equal-dollar trades at entry and exit closes.
- The roadmap lists PIT data correctness as "in progress" and CPCV/PBO as "planned", so there is no validation gate yet.
- Personas are famous-investor role-play with no stated mechanism. VISION.md admits they are "stylized approximations".

### 2.3 daily_stock_analysis — quality 3.5

**Purpose.** A production-grade daily bot that writes LLM "decision dashboards" for A, HK, US, JP, KR and TW watchlists and pushes them to WeChat, Feishu, Telegram, Slack and email. It has a multi-agent mode (technical, intel, risk, decision, portfolio agents in `src/agent/agents/`), an MCP server (`src/mcp_server.py`), a backtest-of-advice service and around 326 test files.

**Best ideas.**

1. **One-way risk override** (`src/agent/risk_override.py`). `_VALID_DOWNGRADE_TRANSITIONS = {BUY→HOLD, BUY→SELL, HOLD→SELL}`. A veto must be exactly BUY→HOLD. `validate_risk_application_transition` raises on any contradictory record: an applied override that does not change the signal, a `to_signal` that differs from the post-risk signal, or an upgrade. Every outcome has an exhaustive reason enum (`NO_RISK_EVIDENCE`, `OVERRIDE_DISABLED`, `POST_RISK_SIGNAL_ALREADY_WITHIN_RISK_LIMIT`, …). The risk agent can make things more conservative and nothing else.
2. **Disagreement summary as structured input** (`src/agent/disagreement.py`). Pure functions count bullish and bearish opinions and the severity of risk flags. Invalid opinions are partitioned out before synthesis.
3. **Market-phase and partial-bar guardrails** (`src/phase_decision_guardrail.py`). Phase context includes `is_partial_bar`, `effective_daily_bar_date` and `minutes_to_close`. In premarket, non-trading or unknown phases, or when core data blocks (quote, daily bars, technicals) are degraded, the decision is forced to a conservative action.
4. **Data-quality normalisation** (`src/services/decision_signal_data_quality.py`). Many vendor strings map onto an ordered severity scale (high/medium/low/poor/unknown) that feeds the reassess guardrails.
5. **Forward-outcome scoring of decision signals** (`src/core/backtest_engine.py`, `src/services/decision_signal_outcome_service.py`). Horizons are 1/3/5/10 days with a ±2% neutral band. Each signal gets hit, miss or neutral, an engine version string, and stop/target first-hit tracking. When stop and target are touched in the same bar, it records `first_hit="ambiguous"` and assumes the stop came first, which is the conservative choice. It also reports an ambiguous rate.

**Red flags.**
- Advice direction is parsed by keyword lists (`_BULLISH_KEYWORDS` in `core/backtest_engine.py`).
- Evaluation is per-signal hit rate, not a portfolio with costs.
- There is no cutoff or contamination handling.
- Sponsor banners for LLM resellers sit in the README.
- The real value is ops (scheduling, notifications), not alpha.

### 2.4 TradingAgents (TauricResearch) — quality 3

**Purpose.** The canonical "LLM trading firm" from arXiv 2412.20138.

**Architecture** (`tradingagents/graph/setup.py`, `conditional_logic.py`). The flow runs: analysts (market, sentiment, news, fundamentals, each a tool-calling loop) → bull and bear researchers alternate for `2 × max_debate_rounds` turns → Research Manager (`ResearchPlan`) → Trader (`TraderProposal`) → aggressive, conservative and neutral risk debaters for `3 × max_risk_discuss_rounds` turns → Portfolio Manager (`PortfolioDecision`, five tiers: Buy/Overweight/Hold/Underweight/Sell). It uses dual LLMs, `deep_think_llm` and `quick_think_llm` (`default_config.py`), SQLite checkpoint resume and an append-only markdown memory log.

**Best ideas.**

1. **Structured output on the decision nodes only** (`tradingagents/agents/schemas.py`). Pydantic field descriptions double as the output instructions, and each provider's native mode is used (json_schema, response_schema, or tool-use). A `_NULLISH_FLOAT` coercion turns "N/A", "none" and "tbd" into `None` so optional numbers don't fail validation. `SentimentReport` has a band and a 0–10 score, with explicit band/score consistency guidance.
2. **Deterministic verification snapshot** (`tradingagents/dataflows/market_data_validator.py`). A fixed indicator set (EMA10, SMA50/200, RSI, Bollinger, MACD, ATR) is computed from OHLCV on or before the analysis date. The cutoff is re-applied defensively, and the analyst is told to treat the snapshot as ground truth for any exact number. This responds to a real bug: confabulated Bollinger levels (#830).
3. **Look-ahead-safe news windows** (`tests/test_news_lookahead.py`, `dataflows/yfinance_news.py::_in_news_window`). The upper bound is exclusive (midnight-after excluded, #1126). Timestamps are UTC-aware rather than host-local. *Undated articles are excluded in historical windows* and kept only in a live window. Financial statements are filtered by column date (`stockstats_utils.filter_financials_by_date`).
4. **Fail-loud config** (`default_config.py::_coerce`). A misspelled boolean env var raises at startup instead of silently misconfiguring an unattended run.

**Red flags.**
- **Reflection memory leaks the future.** `_resolve_pending_entries` (`graph/trading_graph.py` ~L296) fills in any pending entry's 5-day return from live yfinance, whatever the current `trade_date`. `get_past_context` (`agents/utils/memory.py` ~L70) injects the most recent *resolved* lessons into the PM prompt without filtering on `entry_date + holding_days ≤ trade_date`. In a historical replay, or any out-of-order run, the PM sees realised outcomes it could not have known.
- **Fundamentals are not PIT.** `get_fundamentals` uses `yf.Ticker.info` (a current snapshot; the arg says "curr_date not used"). Statements are filtered by *fiscal period end*, not filing date, so they leak 1–2 months.
- OHLCV is yfinance-adjusted as of today.
- `parse_rating` (`agents/utils/rating.py`) falls back to the first rating word in prose and **defaults to "Hold"**, so a parse failure looks like a real vote.
- The outcome return is close(t)→close(t+5), i.e. same-close entry.
- **Cost.** About 4 analysts × (2–4 tool rounds) + 2R debate + RM + trader + 3R risk + PM + reflection is roughly 15–25 LLM calls per ticker-day, each with growing concatenated context. At 500 names that is about 10k calls a day. The architecture cannot reach cross-sectional breadth.
- The paper's performance claims rest on a few tickers over a few months, inside model training windows. There is no in-repo evaluation harness.

### 2.5 multi-agent-hedgefund ("Aegis Flux") — quality 2.5

Ollama-local LangGraph with technical, fundamental and sentiment agents plus a Tavily data scout. Conflicting views trigger `AgentDebate` for up to 5 rounds (`src/agents/consensus.py`), followed by a PM, a FastAPI service and a HITL CLI (`src/cli/hitl.py`).

**Best idea:** `src/graph/guardrails.py`. It defines a `ReviewTrigger` enum (LOW_CONFIDENCE, HIGH_RISK, CONFLICTING_SIGNALS, LARGE_POSITION, VOLATILE_MARKET, UNUSUAL_PATTERN, DATA_QUALITY) and a two-threshold confidence scheme: below 0.50 means no action, 0.50–0.75 means act but with human review, above 0.75 is auto. Review is required when bullish and bearish signals coexist or fewer than 2 agree, and there is an `always_review_decisions=["SELL","STRONG_SELL"]` list.

**Red flags:** a debate where agents "argue their position" is anchoring theatre. There is no backtest, no PIT and no costs. "Production ready" is a marketing claim.

### 2.6 AI-Trader (HKUDS) — quality 2

A social platform where external agents register and post signals, paper-trade and copy-trade. The README tells agents to fetch and follow a remote SKILL.md to self-register. That is an instruction inside data; I noted it and did not act on it.

**Ideas:**
- `service/server/tests/test_realtime_trade_price_guard.py`: the server ignores the client-submitted price and fills at a fetched quote.
- `service/server/signal_quality.py` plus `research/schemas/predictions.schema.json`: each signal is turned into a prediction record (`direction`, `target_price`, `target_probability`, `confidence`, `horizon_start_at`, `horizon_end_at`, `invalid_if`) and scored for verifiability and duplication.

**Red flags:** direction is extracted by keywords ("not a buy" counts as up), `horizon_end_at` is always None, and the points and leaderboard economy rewards activity, not skill.

### 2.7 agent-hedgefund — quality 2

An Agentuity-hosted chat agent (`agents/hedge_fund/`). Its controller routes the query to search, then TA and sentiment tools, then an action parser, then a risk service, then an LLM PM. **Only good idea:** `services/risk_manager_service.py` computes the position size from a deterministic score clamped to 1–15%. **Flaws:** user "risk tolerance" is parsed from words ("very aggressive" → 0.9), there is no backtest, and the LLM's `PortfolioDecision.quantity` is advisory but unbounded.

### 2.8 vn-stock-ai-hedgefund — quality 1.5

A TradingAgents clone for Vietnamese equities using Agno. In `backtester.py`, the action is regex-parsed (`Action:\s*(BUY|SELL|HOLD)`), any exception becomes hold, quantity is always 1, fills happen at the same day's close, and there are no costs. The `vectorbt` SMA-crossover engine is unrelated to the agents. Skip.

### 2.9 HedgeFund-AgentsOrch — quality 1.5

A LangGraph supervisor-router (`Orquestra.py`) that sends a query to the fundamental, valuation and/or price ReAct analysts, followed by a summary "portfolio manager". It is a demo with no decisions or evaluation. The one point worth noting is that routing to only the analysts a query needs is a cost lever.

### 2.10 IBKR-AIHedge — quality 1

`ibkr_integration.py::execute_single_trade` maps the LLM's `action`/`quantity` straight to `place_order(..., "MKT")`. The `max_position_size`, `max_daily_trades` and `stop_loss_pct` settings in `config.py` are declared but never enforced on that path. Order IDs come from a local counter, there is no idempotency, and the imported `src/agents/*` are missing from the repo. This is a textbook example of what principle A1 forbids.

### 2.11 AutoHedge — quality 1

Four prompt-chained agents (`autohedge/workers.py`): Director, Quant, Risk (which "provides" position size and drawdown risk in prose) and Execution (which "generates" order type, quantity, SL/TP). It markets itself as "enterprise-grade" and "full autonomous trading on Solana". The committed `logs/trades_*.csv` show BTCUSDT at roughly 860 with repeated identical prices, which looks synthetic. Skip.

### 2.12 ai-hedge-fund1 (undervalued.ai) — quality 1

A README and a chart. It claims +40.3% vs S&P +15.8% from Feb 2025, with real capital only since Jan 2026, and says the system is proprietary. There is no methodology, no costs, no risk-adjusted metric and no audited record. The only lesson is that a claimed live track record is not evidence without a verifiable trade log, and even then it is a single path of about 1 year.

---

## 3. Cross-cutting synthesis

**Agent role designs.** The analyst → debate → manager → risk → PM org chart (TradingAgents, vn-stock, Vibe presets, Aegis Flux) is everywhere. In none of these repos has anyone shown that it beats a single grounded call. Debates add cost and anchoring: each agent argues an assigned side or its first position. The roles that have *structural* value are the ones whose output is constrained by code:
- daily_stock_analysis's risk agent can only downgrade.
- ai-hedge-fund's personas emit one bounded scalar and abstain on failure.
- TradingAgents' PM uses a typed five-tier enum.

**How LLM output becomes positions.** There are three patterns, from worst to best:
1. The LLM writes the quantity or order (IBKR-AIHedge, AutoHedge, agent-hedgefund).
2. The LLM writes prose and a regex extracts a rating that defaults to Hold (TradingAgents, vn-stock, daily_stock_analysis's evaluation).
3. The LLM fills a typed schema, the result maps to a bounded score, and deterministic blending and clamping produce weights (ai-hedge-fund v2).

Our gate is pattern 3. ai-hedge-fund's blend and clamp is essentially our SPEC-04.5 plus SPEC-05, minus the allocators.

**Guardrails.** The best guardrails all sit *outside* the LLM and fail closed:
- Vibe's mandate gate and HALT file.
- daily_stock's transition validator and phase guardrail.
- ai-hedge-fund's ClampEvent.

LLM "risk managers" (AutoHedge, TradingAgents' risk debate, agent-hedgefund's PM) are not guardrails.

**PIT and contamination.** There are two separate problems:
- **(a) Data PIT.** TradingAgents' news windows and ai-hedge-fund's filing-date filtering are good. TradingAgents' fundamentals and memory are not.
- **(b) Model contamination,** meaning the LLM remembers what happened after `as_of`. Only Vibe-Trading even names it (run-card warnings, `training_cutoff` in the strict bench). ai-hedge-fund's date-free rendering is a partial accidental mitigation. The ticker is still in the prompt, so the model can still recall outcomes.

No repo anonymises entities or measures memorisation. Our hard reject of `as_of ≤ cutoff` is stricter than anything here. What we lack is (i) PIT on the *evidence* items themselves, (ii) PIT on agent *memory*, and (iii) a way to measure contamination on pre-cutoff data for development.

**Tool and data interfaces.** The useful pattern is a deterministic, pre-computed snapshot that the LLM reads, rather than free tool exploration: ai-hedge-fund's `FundamentalsSnapshot` and TradingAgents' verification snapshot. Snapshots are hashable (cache, replay), PIT-filterable in one place, and keep arithmetic in Python. Free tool loops (TradingAgents analysts, Vibe's agent loop) are where look-ahead and confabulation creep in.

**Cost.** ai-hedge-fund's content-hash cache means one call per persona per *new filing*, about 4 per name per year. TradingAgents needs about 20 calls per name per day. That is a 1,000× difference. For a cross-sectional book where IR ≈ IC·√breadth, only the first is viable.

**Evaluation.** Nobody evaluates agents the way we evaluate signals (IC, DSR, costs, purged CV). daily_stock_analysis's per-signal hit rate with a neutral band and Vibe's harness verifier with its NOT_EVALUABLE category are the most honest. Our ledger, PSR/DSR and IC triage can be applied unchanged if agent output is just a C2 Scores frame. That should be the explicit integration point.

**Fit with SPEC-04 §04.6.** The gate already covers future-dated signals, universe, evidence presence, registered model, contamination and conviction. This group suggests adding:
- evidence *PIT*
- evidence *resolvability*
- numeric grounding
- abstain vs FLAT semantics
- prompt and snapshot hashing for replay and cost
- a downgrade-only "risk opinion" channel
- PIT-bounded agent memory
- a per-agent prediction ledger scored like any other signal

---

## 4. Proposals for our system (ranked)

### P1. Evidence store with PIT check and resolvability for the agent gate
- **Rationale.** "Evidence non-empty" is a weak check, because an LLM can cite fake IDs or post-`as_of` documents. An agent score is only valid if every cited fact was knowable at `as_of`. Otherwise the backtest IC of the agent sleeve is inflated by look-ahead, exactly as with any feature. Enforcing this deterministically turns "ground-or-abstain" from a request into a property.
- **Source.** TradingAgents `yfinance_news._in_news_window` (exclusive bound, UTC, undated excluded in backtests); ai-hedge-fund filing-date filtering.
- **Where.** L1 `data/evidence.py` (new) plus `signals/agent_gate.py`; extend SPEC-04 §04.6 and SPEC-01.
- **Interface.**
  ```python
  class EvidenceItem(BaseModel):
      evidence_id: str            # sha256(source, uri, content)[:24]
      source: str; uri: str | None
      published_at: datetime | None   # UTC-aware
      available_at: datetime          # when WE could have seen it (>= published_at)
      content_sha256: str; kind: Literal["filing","news","transcript","price_snapshot","other"]
  class EvidenceStore(Protocol):
      def get(self, ids: list[str]) -> dict[str, EvidenceItem]: ...
  gate(..., evidence_store: EvidenceStore, decision_time: datetime, mode: Literal["backtest","live"])
  ```
  New rejection reasons: `UNRESOLVED_EVIDENCE` (unknown ID), `EVIDENCE_AFTER_DECISION` (`available_at > decision_time`), `UNDATED_EVIDENCE_IN_BACKTEST`.
- **Acceptance.**
  - AC-a: a signal citing one item with `available_at = decision_time + 1µs` is rejected.
  - AC-b: undated evidence is rejected in backtest mode and accepted in live mode.
  - AC-c: an unknown ID is rejected.
  - AC-d: timezone-offset timestamps compare correctly (the `+05:00` case).
- **Effort.** M. **Dependencies:** none (store can be Parquet + DuckDB). **Risks:** `available_at` for vendor news is often approximate, so add a configurable `ingest_lag` and record it. Live vs backtest asymmetry must be explicit in the config hash.

### P2. Deterministic snapshot → prompt, with content-hash cache and full prompt record
- **Rationale.**
  - Reproducibility: the same snapshot gives the same prompt and the same cached response, so backtests are deterministic and replayable.
  - Cost: calls happen only when the information set changes, about 1,000× cheaper than per-day agent loops, which is what makes cross-sectional breadth affordable.
  - Correctness: arithmetic stays in Python, and PIT filtering happens in exactly one function.
- **Source.** ai-hedge-fund `features/snapshot.py`, `llm/cache.py`; TradingAgents `market_data_validator.py`.
- **Where.** New `agents/` package at L3 (allowed to import L1–L2) plus `core/hashing`. Agent output remains `AgentSignal`. New SPEC-08 "Agent layer" or SPEC-04 §04.7.
- **Interface.**
  ```python
  class Snapshot(Protocol):
      kind: str; as_of: date
      def content_hash(self) -> str: ...        # excludes as_of
      def render(self) -> str: ...              # date-free; no prices after as_of
      def evidence_ids(self) -> list[str]: ...
  class PromptRecord(BaseModel):
      key: str  # sha256(agent_id, model_id, prompt_version, system, user)
      agent_id: str; model_id: str; prompt_version: str
      snapshot_hash: str; system: str; user: str; response: str
      parsed: dict | None; parse_error: str | None
      usage: dict  # input/output tokens, $ cost, latency_ms
      created_at: datetime
  def run_agent(agent, snapshot, llm, cache) -> AgentSignal | Abstain
  ```
  `prompt_hash` in `AgentSignal` is this key, and `evidence` defaults to `snapshot.evidence_ids()`.
- **Acceptance.**
  - Two `as_of` dates with an identical snapshot produce one LLM call (mock counter = 1).
  - A changed system prompt gives a new key.
  - The cached record round-trips to an identical `AgentSignal`.
  - A parse failure persists the raw response.
- **Effort.** M. **Dependencies:** P1 for evidence IDs. **Risks:** a stale cache after a vendor restatement. The snapshot hash must include the data version (store version ID). Model non-determinism makes cache hits the source of truth for backtests, which needs documenting.

### P3. Distinguish ABSTAIN from FLAT end-to-end
- **Rationale.** "No opinion" coded as 0 dilutes real views and biases blended scores toward zero in a way that is correlated with LLM failure rate (outages, parse errors). It also corrupts IC statistics, since a fake neutral prediction gets scored. C2 already says NaN means no opinion, so the gate must emit NaN, never 0, for failures.
- **Source.** ai-hedge-fund `portfolio/construction.py`, `signals/llm_agent.py` failure contract; anti-pattern TradingAgents `parse_rating(default="Hold")`.
- **Where.** `signals/agent_gate.py`, `signals/strategies.composite`, SPEC-04 §04.6.
- **Interface.** Add `Abstain(BaseModel): symbol; as_of; agent_id; reason: Literal["LLM_ERROR","PARSE_ERROR","INSUFFICIENT_DATA","TIMEOUT"]`. `gate()` returns `(scores, rejections, abstentions)`. FLAT gives 0.0 and abstain gives NaN. `composite` uses a nan-aware weighted mean whose denominator excludes NaN.
- **Acceptance.**
  - A composite of {A: +0.8, B: abstain} equals 0.8, while {A: +0.8, B: FLAT} equals 0.4.
  - The abstention rate is logged per agent per day.
  - A preflight alarm fires when the abstention rate is above a threshold (for example 30%).
- **Effort.** S. **Dependencies:** none. **Risks:** a single surviving agent gets full weight. Pair it with a min-coverage rule (score only if ≥ k agents voted) or shrink toward 0 by coverage.

### P4. PIT-bounded agent memory and outcome ledger (fixes the TradingAgents leak)
- **Rationale.** Any feedback loop that feeds realised outcomes back into prompts is a feature built from forward returns. It must obey the same `available_at` rule as labels, or the backtest silently trains on the future. A ledger of resolved predictions is also the substrate for evaluating agents (P5).
- **Source.** TradingAgents `memory.py`, `trading_graph._resolve_pending_entries` (the flaw); AI-Trader prediction schema (`horizon_end_at`, `invalid_if`); daily_stock_analysis outcome service.
- **Where.** `agents/memory.py` (new), backed by the research ledger; SPEC-08.
- **Interface.**
  ```python
  class AgentPrediction(BaseModel):
      signal: AgentSignal; decision_time: datetime
      horizon_end: date                 # as_of + horizon_days (trading days)
      resolved_at: datetime | None      # = available_at of the horizon_end bar
      realized_ret: float | None; benchmark_ret: float | None
      outcome: Literal["hit","miss","neutral"] | None
  def past_context(agent_id, symbol, as_of: datetime, n: int) -> list[AgentPrediction]:
      """ONLY predictions with resolved_at <= as_of."""
  ```
- **Acceptance.**
  - In a replay over dates d1 < d2, the context at d2 never contains a prediction whose `horizon_end ≥ d2`. This is a property test over random dates.
  - Resolution uses next-open entry, consistent with the backtester, not same-close entry.
- **Effort.** M. **Dependencies:** P2. **Risks:** memory-in-prompt changes the prompt every day, which destroys cache hit rates. Default memory off, and treat "memory on" as a separate agent version counted as a separate trial.

### P5. Treat each (agent, model, prompt_version) as a strategy: registry, trial counting and standard validation
- **Rationale.** An agent is a signal generator with unusually many degrees of freedom (prompt wording, model, temperature, persona). Each variant tried is a trial for DSR and FDR. Without this, prompt iteration is p-hacking. Scoring through the same IC, purged CV and cost pipeline is the only honest way to decide whether an agent earns risk budget.
- **Source.** Gap found across the whole group. ai-hedge-fund's `AlphaModel` unification and Vibe's hypothesis registry (`src/hypotheses/registry.py`: exploring/testing/validated/rejected/monitoring) point the way.
- **Where.** `signals/strategies` registry plus `research/ledger`; SPEC-03 and SPEC-04.
- **Interface.**
  - `register_agent_strategy(agent_id, model_id, prompt_version, snapshot_kind) -> StrategyName` gives `"agent:{agent_id}@{prompt_version}:{model_id}"`.
  - A ledger row per variant carries `n_trials` incremented by the family `agent_id`.
  - Promotion requires the same gates as `ml_ridge`: OOS IC, DSR with family trials, a cost grid, and only post-cutoff dates.
- **Acceptance.**
  - Ledger trial counts increase per prompt_version.
  - The promotion gate refuses an agent whose evaluated window has any date ≤ cutoff.
  - A report shows the agent's IC vs a random-control baseline (P7).
- **Effort.** M. **Dependencies:** P2, P4; existing ledger and DSR. **Risks:** post-cutoff windows are short (months), so statistical power is low. Expect most agents to stay "monitoring" for a long time. That is the correct outcome, not a bug.

### P6. Downgrade-only risk-opinion channel
- **Rationale.** LLM "risk managers" can usefully read text such as a fraud allegation, a litigation 8-K or a going-concern note. They must never add exposure, though: a one-way ratchet bounds the harm of a hallucination to lost opportunity, never added risk. This is principle R5 applied to agents.
- **Source.** daily_stock_analysis `src/agent/risk_override.py` (transition validator, reason enum); ai-hedge-fund "never redistribute" clamp.
- **Where.** `portfolio/overlays` (L4), consumed after `scores_to_weights` and before constraints; SPEC-05.
- **Interface.**
  ```python
  class RiskFlag(BaseModel):
      symbol: str; as_of: date; action: Literal["VETO_NEW_LONG","VETO_NEW_SHORT","CAP","EXIT"]
      cap_abs_weight: float | None; evidence: list[str]; agent_id: str; trace_id: str
  def apply_risk_flags(w: pd.Series, w_prev: pd.Series, flags, gate_cfg) -> tuple[pd.Series, list[ClampEvent]]
  ```
  The invariant is `|w_out[i]| ≤ |w_in[i]|` and `sign(w_out[i]) ∈ {sign(w_in[i]), 0}`. Freed weight goes to cash and is never redistributed. Flags pass through the P1 evidence gate.
- **Acceptance.**
  - A property test over random weights and flags: no flag ever increases |w| or flips sign.
  - Each application emits a `ClampEvent(before, after, reason)`.
  - A flag without evidence is rejected.
- **Effort.** S. **Dependencies:** P1. **Risks:** over-vetoing silently drags the book toward cash. Track a veto rate and the counterfactual P&L of vetoed names as a monitored metric.

### P7. Mandatory random-control baseline in IC triage
- **Rationale.** IC is noisy, and its null distribution depends on universe, horizon and overlap. Comparing each candidate against same-universe shuffled controls estimates the empirical null directly. That is more robust than assuming iid t-stats, and especially important for agent signals with sparse, clustered coverage.
- **Source.** Vibe-Trading `src/factors/bench_runner_strict.py` (keyword-only `random_control`, N seeds, alive/train_only/reversed/noise buckets, non-overlapping h > 1).
- **Where.** `research/ic.py` triage; SPEC-03.
- **Interface.** `ic_triage(scores, fwd, *, random_control: bool, n_controls=20, seed, horizon) -> DataFrame[..., ic_mean, ic_t, null_ic_mean, null_ic_p95, verdict]`, with verdict in {ALIVE, TRAIN_ONLY, REVERSED, NOISE}. Shuffling is *within date* (cross-sectional permutation), which preserves coverage and time structure.
- **Acceptance.**
  - A pure-noise synthetic signal gives NOISE in ≥ 95% of seeds.
  - A planted signal gives ALIVE.
  - Calling without `random_control` raises `TypeError`.
- **Effort.** S. **Dependencies:** none. **Risks:** compute cost scales with N, so cache the shuffles.

### P8. Numeric-claim grounding check on agent theses
- **Rationale.** The thesis is shown to humans and stored as rationale. If it cites numbers that don't match the data, reviewers will trust a wrong story, and confabulation is also a symptom of a degraded call. A deterministic check that every declared figure matches a snapshot field within tolerance is cheap and catches the main LLM failure mode in finance.
- **Source.** Vibe-Trading `evals/grounding/*` (declared figures block `value|role|ref`, matched to tool evidence by field path); TradingAgents verification snapshot.
- **Where.** `signals/agent_gate.py` (optional check) plus the snapshot from P2; SPEC-04 §04.6.
- **Interface.** Add `figures: list[Figure]` to `AgentSignal`, with `Figure(value: float, ref: str /* "snapshot.field.path" */, unit: str | None)`. The gate resolves `ref` against `snapshot.as_dict()` with `rel_tol=1e-6` (configurable rounding band), giving `UNGROUNDED_FIGURE` or `UNRESOLVED_FIGURE_REF`. Optionally, scan the thesis for numerals not declared in `figures` → warning.
- **Acceptance.**
  - A thesis claiming ROE 25% when the snapshot says 0.18 is rejected.
  - A rounding within band passes.
  - Free-text numerals without a declaration raise a warning, not a reject (v1).
- **Effort.** M. **Dependencies:** P2. **Risks:** over-strictness invites the model to omit figures. Keep it to declared figures only, and measure the reject rate.

### P9. Contamination measurement for development: entity-masked and date-free prompts plus a cutoff policy
- **Rationale.** The hard `as_of > cutoff` rule leaves very little history to evaluate on. For *development only*, we can bound memorisation: run the same snapshot with the ticker and name replaced by an anonymous ID and with dates removed, then measure the gap in agreement and IC between masked and unmasked runs. A large gap means the model is recalling, not reasoning. Production promotion still needs post-cutoff data. Unknown cutoffs are treated as contaminated, i.e. the gate rejects.
- **Source.** ai-hedge-fund date-free `render()`; Vibe-Trading run-card cutoff warnings ("unknown cutoff → assume memory"). Masking is our own extension.
- **Where.** `agents/contamination.py` (research-only, nothing in prod imports it), `model_cutoffs` config; SPEC-08 and SPEC-04.
- **Interface.**
  - `mask_snapshot(snap) -> Snapshot` replaces ticker, name and sector-specific proper nouns and shifts fiscal dates to relative ("t-1Q").
  - `contamination_report(agent, snaps, llm) -> {agree_rate, ic_masked, ic_unmasked, delta}`.
  - Run cards carry a `model_cutoff` field and a `contaminated_window: bool`.
- **Acceptance.**
  - A masked render contains no ticker or name string (regex test).
  - A model missing from `model_cutoffs` is rejected (already `UNREGISTERED_MODEL`).
  - Every backtest run card states its cutoff exposure.
- **Effort.** M. **Dependencies:** P2. **Risks:** financial profiles are fingerprintable (mega-cap revenue scales), so masking reduces memorisation but does not eliminate it. Never use masked pre-cutoff results for promotion.

### P10. Agent mandate: structural DENY vs quantitative PAUSE, with consent expiry
- **Rationale.** When agents eventually influence live books, the *agent sleeve* needs its own budget that the agent cannot edit. Distinguishing structural violations (never allowed) from quantitative ones (allowed with human re-authorisation) keeps automation safe without forcing a binary choice between halting and permitting. Consent expiry forces periodic human review of a sleeve that is drifting.
- **Source.** Vibe-Trading `src/live/enforcement.py`, `order_guard.py`, `mandate/model.py`; multi-agent-hedgefund `ReviewTrigger`.
- **Where.** L6 `execution/pretrade.py` extension plus `live/runner` preflight; SPEC-06.
- **Interface.**
  ```python
  class SleeveMandate(BaseModel):
      sleeve: str; schema_version: int; expires_at: datetime; approved_by: str
      max_gross: float; max_name_weight: float; max_turnover_daily: float
      allowed_symbols: set[str] | None; excluded: set[str]
  def check_sleeve(targets, prev, mandate, now) -> Literal["ALLOW"] | Breach(kind="STRUCTURAL"|"QUANTITATIVE", detail)
  ```
  Structural breaches drop the sleeve's orders for the day. Quantitative breaches clamp to the limit and queue a review item. An expired or unknown schema means the sleeve is flat.
- **Acceptance.**
  - An expired mandate yields zero agent-sleeve orders.
  - An excluded symbol is a structural breach.
  - Over-turnover is a quantitative breach with a review record.
  - Checks are fail-closed on missing prices.
- **Effort.** M. **Dependencies:** existing pre-trade checks. **Risks:** too many config surfaces. Keep one mandate file per sleeve, hashed into the config hash that preflight already checks.

### P11. Out-of-band HALT sentinel in addition to the latched kill switch
- **Rationale.** A kill switch that lives in process state cannot be tripped if the process is hung or a bug sits in the code path. A file whose existence means halt can be tripped by a human, cron or watchdog with `touch`, and malformed contents still halt. It costs almost nothing and removes a single point of failure.
- **Source.** Vibe-Trading `src/live/halt.py`.
- **Where.** `live/killswitch` and preflight; SPEC-06.
- **Interface.** `halt_flag_set(runtime_root, broker: str | None) -> bool`. A global file overrides per-broker files. It is checked in preflight *and* immediately before each `Broker.submit`.
- **Acceptance.**
  - Touching the HALT file between preflight and submit prevents submission.
  - An unreadable or garbage HALT file still halts.
  - The halt reason is journaled.
- **Effort.** S. **Dependencies:** none. **Risks:** a stale HALT file left behind blocks trading. Preflight should report the halt's age loudly.

### P12. Partial-bar and data-quality guard before any signal (agent or not)
- **Rationale.** A daily strategy run during the session, or on a feed that delivered a partial bar, computes features on an incomplete close. That is a silent, non-reproducible look-ahead or look-behind. Agents are particularly exposed, because they read "today's" quotes from tools. A deterministic phase check plus a data-quality severity scale lets the runner abstain or downgrade instead of trading on bad data.
- **Source.** daily_stock_analysis `src/phase_decision_guardrail.py` (`is_partial_bar`, `effective_daily_bar_date`, conservative phases), `decision_signal_data_quality.py`.
- **Where.** `live/preflight` plus `data/validation`; SPEC-01 and SPEC-06.
- **Interface.**
  - `bar_completeness(panel, calendar, now) -> {effective_bar_date, is_partial}`.
  - `DataQuality = Literal["high","medium","low","poor","unknown"]`.
  - Preflight fails if `is_partial` or quality ≤ "low" for more than X% of the universe.
  - The agent gate rejects with `DEGRADED_DATA` when the snapshot quality is ≤ "low".
- **Acceptance.** Running at 15:00 exchange time on a trading day reports `is_partial=True` and halts. A synthetic stale feed triggers DEGRADED_DATA.
- **Effort.** S. **Dependencies:** exchange calendar (exists). **Risks:** vendor timestamps are unreliable around holidays and half-days. Use the calendar's close times, not vendor flags.

### P13. Dispersion-aware agent aggregation instead of debate
- **Rationale.** Debate rounds cost N× more and anchor agents on each other, so the views stop being independent and the variance reduction from averaging is lost. Independent single calls, aggregated deterministically, keep the diversification benefit. Cross-agent disagreement can then shrink the score, which acts as a free uncertainty estimate.
- **Source.** daily_stock_analysis `disagreement.py`; multi-agent-hedgefund conflict trigger. The anti-pattern is the TradingAgents and Aegis Flux debates.
- **Where.** `signals/agent_gate.aggregate` (new function); SPEC-04.
- **Interface.** `aggregate(signals_by_agent, weights, min_votes=2, shrink="dispersion") -> Scores`. The score is `mean_w(s) × (1 − λ·std(s))₊`, with NaN when votes < min_votes. Dispersion is also logged as a diagnostic.
- **Acceptance.**
  - Unanimous views keep full magnitude.
  - Split views shrink toward 0.
  - On a synthetic panel where agents are noisy copies of the truth, aggregated IC beats the best single agent.
  - A debate variant, if ever tried, must show IC gain per dollar in the ledger before adoption.
- **Effort.** S. **Dependencies:** P3. **Risks:** correlated agents (same base model) give false agreement. Weight by agent-family diversity and count families, not agents.

### P14. Per-run LLM cost and usage accounting in the run card and ledger
- **Rationale.** The economics of an agent sleeve are cost per unit of IC. Without per-call token and cost logs we can't compare a 20-call debate with a 1-call snapshot, budget daily runs, or detect runaway loops. It also sets up a hard budget kill (abort the agent stage, abstain, and let the core run).
- **Source.** Vibe-Trading `llm_usage.json` in the harness and the swarm runtime's usage merging; TradingAgents' configurable `llm_max_retries`.
- **Where.** `agents/` plus the run-card section of the ledger; SPEC-08 and `05_operations`.
- **Interface.** Each `PromptRecord.usage` carries `{input_tokens, output_tokens, cached: bool, usd, latency_ms, retries}`. The daily run aggregates to `agent_cost_usd` and `calls`. Config `agent_budget_usd_daily` aborts the stage, producing all abstentions with reason `BUDGET`.
- **Acceptance.** A run card shows calls, cache-hit rate and $ cost. Exceeding the budget yields abstentions, and the core strategies still trade.
- **Effort.** S. **Dependencies:** P2. **Risks:** provider pricing drifts. Keep the price table versioned in config.

---

## 5. Do NOT adopt

1. **LLM-generated quantities, sizes, stops or orders** (IBKR-AIHedge `execute_single_trade`, AutoHedge Execution agent, TradingAgents `TraderProposal.position_sizing`/`entry_price`, agent-hedgefund `PortfolioDecision.quantity`). They violate A1 and R5. Sizing is a function of covariance, costs and limits, which the LLM cannot see or compute reliably.
2. **LLM "risk manager" or risk debate as a control** (AutoHedge, TradingAgents' aggressive/conservative/neutral debaters). Prose is not a limit. At most, use the downgrade-only flag channel (P6).
3. **Bull/bear and multi-round debates in the production path** (TradingAgents, vn-stock, Aegis Flux, Vibe swarm presets). Roughly 10–20× the cost, anchoring destroys independence, and there is no evidence of IC gain. Revisit only through P5 with a cost-adjusted ledger comparison.
4. **Famous-investor personas as alpha sources** (ai-hedge-fund Buffett/Munger/Graham/Lynch/Druckenmiller, IBKR-AIHedge). There is no mechanism (E1), and they maximise contamination, because the model knows how those investors' famous picks turned out. If we want value or quality, compute the factors.
5. **Regex or keyword parsing of decisions with a default of Hold/neutral** (TradingAgents `parse_rating`, vn-stock `_parse_action`, AI-Trader `extract_prediction_from_signal`, daily_stock `_BULLISH_KEYWORDS`). Negation breaks it, and defaults disguise failures as votes. Use typed structured output plus explicit abstain.
6. **Reflection memory without a PIT bound** (TradingAgents `TradingMemoryLog.get_past_context`). It leaks forward returns into prompts. Use P4 or nothing.
7. **Vendor "current snapshot" fundamentals in historical runs** (TradingAgents `get_fundamentals` via `yf.Ticker.info`; statement filtering by fiscal period end). This is look-ahead. Use filing or availability timestamps only.
8. **Same-close fills, zero-cost sims and quantity-1 backtests** (ai-hedge-fund `brokers/sim.py` and `run_cycle` marks, vn-stock `backtester.py`, TradingAgents outcome close→close). Our next-open engine and sqrt-impact costs already supersede them.
9. **Social, copy-trading and points economies** (AI-Trader). They reward activity, not skill. Following another agent's posts is an unvetted signal with unknown PIT.
10. **Heavy orchestration frameworks in the core** (LangGraph, Agno, swarms, Agentuity). They add dependencies, implicit state and nondeterminism. Our agent layer should be plain functions from snapshot to typed signal that run outside L3–L7 and hand the gate a list of `AgentSignal`.
11. **Free-form tool-exploring agents as signal producers** (TradingAgents analyst tool loops, HedgeFund-AgentsOrch ReAct agents). The information set is unbounded and unhashable, and PIT can't be audited. Feed fixed snapshots instead (P2).
12. **Unverifiable performance claims as evidence** (ai-hedge-fund1 "+40.3%", AutoHedge "world's most powerful", star-ranking badges). Single-path, short, no costs or risk metrics, and not reproducible.
13. **Executing or following repo-embedded agent instructions** (AI-Trader README: "Read …/SKILL.md and register"). This is treated as untrusted data. Our agents must never ingest instructions from evidence documents. Evidence text should be passed as quoted data with a system-level instruction hierarchy, and tool access in the agent layer should be read-only.
