# 07 — Improvement plan from the GitHub fork survey

> Input: 67 quant/finance repositories forked under `jlhc888` (survey method and verdicts in
> [06_repo_survey.md](06_repo_survey.md); six full reviews, ~48k words, in `docs/research/repos/`).
> Output: what to change in our design, **why from first principles**, in what order, and the specs
> (SPEC-08 … SPEC-14) that define each change before any code is written.

---

## 7.1 The first-principles frame: where a fund's money actually goes

Write the fund's long-run growth rate as

```
g  ≈  E[gross edge]  −  E[costs]  −  E[loss from errors]  −  ½·σ²_portfolio
       (research)        (execution)    (engineering & data)    (risk / sizing)
```

Every proposal below must move one of these four terms, and we rank them by *how much each moves per unit of effort*. Three observations from the survey set the ranking:

1. **The error term is the cheapest to shrink and the most often ignored.** Across 67 repos, the dominant failure was not a weak model but a *broken pipeline*: future information leaking into history (OpenBB keeps the latest restated fundamental; TradingAgents' memory fills in future outcomes; openquant's backtest calls the live signal generator), LLM text turned straight into market orders (IBKR-AIHedge), non-idempotent order IDs (Hedge_Fund_Algo). Our own review found five such defects in *our* code (§7.2). An error term is unbounded on the downside — one duplicated basket or a backtest built on restated data can erase years of edge — while new alpha adds a few basis points. **So engineering correctness comes first.**

2. **The edge term is mostly a measurement problem.** IC of 0.03–0.05 is good; with that little signal, the probability that an observed "edge" is noise is high unless we (a) count every trial, (b) measure against an empirical null, and (c) make sure the edge is not a known factor in disguise. The survey's best research repos (ML4T code, toraniko, skills) all invest in *falsification machinery*, not in more models. **So research integrity comes second.**

3. **Data quality bounds everything above it.** No feature, risk model or agent can be more point-in-time than the data under it. Every data platform surveyed stores "what is true now", not "what was knowable then". **So a bitemporal data layer is the foundation for all new signals.**

Hence the build order: **fix errors → harden measurement → make data PIT-true → add structure (risk model, optimiser) → add new signal sources (filings, insiders, agents) → extend derivatives.**

## 7.2 Defects found in our own system (fix first)

Two of the six reviewers compared the repos against our code and found real bugs. I verified each one.

| # | Defect | First-principles consequence | Found via | Fixed in |
|---|---|---|---|---|
| D1 | `labels.uniqueness_weights` counts concurrency over `[start, end]` instead of `(start, end]`. 1-day labels get weight 0.5 instead of 1; horizon h gets ≈1/(h+1) instead of 1/h. **Verified:** 0.500 vs 1.0 and 0.167 vs 0.200. | A label's return is earned over the bars *after* the decision. Counting the anchor bar invents overlap, biases sample weights and understates effective sample size N_eff (making every SE too large and every promotion decision too conservative — or, when used for weighting, distorting the fit). | ML4T `effective_sample_size` docstring | SPEC-11 §11.1 (amends SPEC-02 §02.7) |
| D2 | Live runner submits orders *then* writes its records. | A crash between "send" and "write" leaves real orders with no local record → duplicate submission on restart. Only `PaperBroker`'s private dedup set hides it. | ml4t-live intent journal | SPEC-08 §08.1 |
| D3 | State files written with `write_text` (non-atomic), no writer lock. | A crash mid-write truncates JSON; two runners (cron overlap) can interleave writes. | ml4t-live `_atomic_write`, `flock` | SPEC-08 §08.1 |
| D4 | Preflight reconciles *persisted positions* vs *broker positions*. | With a real broker orders fill **overnight**, so tomorrow every traded name mismatches → guaranteed false halt on day 2. The paper broker fills instantly, which hid it. Correct identity: `expected = last_snapshot + fills_since`. | ml4t-live reconciliation report | SPEC-08 §08.3 |
| D5 | Pre-trade checks ignore working orders; backtester fills any size (even several × ADV). | Limits apply to the book that *could* exist once open orders fill. 100% fills of illiquid orders overstate capacity and Sharpe exactly where cross-sectional alpha concentrates (small names). | ml4t-live reservations; qlib volume threshold | SPEC-08 §08.5, §08.6 |
| D6 | `rebalance_dates` treated the last date *present in the data* as the period end. Found during Phase 0. | In the live runner the panel always ends today, so every day looked like month-end and a monthly strategy rebalanced daily. Backtest/live parity broke silently. | Phase 0 end-to-end CLI run | SPEC-08 (calendar-based: the next session falls in a new period) |
| D7 | The backtester sized each trade with the *next open's* price and NAV. Found by the Phase 2 parity replay. | A post-close order's share count is fixed at the decision close, so a live system cannot know tomorrow's open. Open-sized backtests quietly benefit from that knowledge, and an overnight gap makes a fully invested book overshoot. | Phase 2 parity design | SPEC-08 §08.7 (`BacktestConfig.sizing="decision_close"`, the default) |
| D8 | `min_variance` / `mean_variance` (SPEC-05) passed daily covariances (~1e-4) straight to SLSQP, whose default tolerance is 1e-6, so the solver stopped at its starting point and returned **equal weights**. Found in Phase 4. | Every "optimised" book was silently equal-weight, so any knockout of optimiser vs simple allocator compared the simple allocator with itself. It also hid the factor model's value: with the solver fixed, factor covariance beats sample covariance by 38% in realised vol. | Phase 4 CVaR ⇄ min-variance cross-check | SPEC-12 (objective rescaled, `ftol` 1e-12) |
| D9 | `historical_cvar` averaged **every** observation at or below VaR. Found in Phase 4. | At a CVaR-optimal book several scenarios tie exactly at VaR; counting all of them dilutes the tail, so the measure disagrees with the quantity being optimised. | Phase 4 LP objective check | SPEC-12 §12.2 (Rockafellar-Uryasev mass, fractional boundary) |
| D10 | `Panel.as_of` / `Panel.between` dropped the security master and reference data. Found in Phase 4. | The live runner's as-of view and the research dev view had no sectors or market caps, so a factor-covariance book would differ between backtest and live (parity break), and G2b silently ran without size/sector factors. | Phase 4 G2b run | SPEC-09 §09.3 (views carry PIT companions) |

Errata closed: the *Options Pricing* book repo's current code prints **our** corrected values (C=47.13/P=15.54; charm −0.102083/−0.111983), confirming the printed book values were transcription/sign errors (D-review §2.3).

## 7.3 The seven themes (each becomes a spec)

| Theme | Moves which term | Spec | Primary sources (best-of) |
|---|---|---|---|
| T1 Durable execution & live operations | error ↓ | **SPEC-08** | ml4t-live (5/5), StockSharp, Vibe mandate gate, QuantHedgeFund governance TTL, qlib exchange |
| T2 Research integrity v2 | edge measured honestly | **SPEC-11** | ML4T code (lifecycle lock, effective-K, PBO), skills, packt-workshop, Vibe random control, alpha-skills lint |
| T3 Point-in-time facts & reference data | error ↓, edge ↑ (new signals) | **SPEC-09** | Equibles (accession-keyed facts), OpenBB fetcher pattern, fonrex consensus & canaries, EDGAR timing rules |
| T4 Factor risk model & neutralisation | σ² ↓, edge measured net of factors | **SPEC-10** | toraniko-alpha101 (with fixes), Quantopian risk template, ML4T attribution |
| T5 Portfolio construction v2 | σ² ↓, costs ↓ | **SPEC-12** | Riskfolio-Lib (CVaR/CDaR LP, risk budgeting, NCO, BL, factor constraints) |
| T6 Agent layer | edge ↑ (text), bounded error | **SPEC-13** | ai-hedge-fund v2 snapshots, daily_stock_analysis downgrade-only risk, Vibe contamination warnings, financial-services isolation |
| T7 Options v2 | correctness of derivatives risk | **SPEC-14** | quantflow (parity forward, eSSVI, Heston/Bates CF pricers), CBOE VIX method |

## 7.4 Why each theme, from first principles

### T1 — Durable execution (SPEC-08)
A trading system is a **state machine with external side effects**. The only correct protocol for side effects under crashes is *write-ahead logging*: durably record the intent, perform the effect, durably record the result; on restart, any intent without a result must be resolved by *asking the counterparty* (`get_order(client_order_id)`), never by guessing. Reconciliation must compare like with like: our belief (`snapshot + journaled fills + working orders`) against the broker's report. Limits are properties of the *reachable* book (positions + working orders), and some risks — daily loss, reject streaks, slippage — are only observable after events, so they need event-driven rules wired to the kill switch. Finally, the only evidence immune to backtest-construction bias is a forward record produced by the production code path itself: hence **shadow → paper → live** with expiring approvals, and a **parity replay test** proving that the live runner and the backtester compute the same thing.

### T2 — Research integrity v2 (SPEC-11)
With N trials of zero true skill the best observed Sharpe is ≈ σ·√(2 ln N). Our DSR counts trials, but *raw* counts are wrong when trials are correlated (20 ridge α values ≈ 2 independent trials) — so we estimate **effective K** from the eigen-spectrum of trial returns, and add **PBO** (how often the in-sample winner is below the out-of-sample median) and **White's reality check**. Statistical tests assume a null distribution; a **random-control baseline** (cross-sectional shuffles within date) *estimates* the null for our actual universe, horizon and overlap. Human behaviour is the largest overfitting channel, so the **holdout lock** moves "touch once" from a rule in a document into code. Most look-ahead bugs are syntactic, so a **static linter** catches them for free.

### T3 — PIT facts (SPEC-09)
Every non-price datum is an **event with a knowledge time**, and many are revised. If a revision overwrites the original, a backtest at date t sees the revision — information from the future. The fix is structural: an **append-only fact table keyed by source document** (SEC accession number), with `available_at` derived from primary timestamps (EDGAR acceptance time), and an `as_of(t)` resolver. Identifiers change (tickers are reused, CUSIPs change, firms delist), so joins must go through a **PIT security master** with validity intervals. Single-source rules cannot catch plausible-but-wrong values, so we add **cross-source consensus and canaries**. Validators are code and can be wrong, so we **mutation-test the validators**.

### T4 — Factor risk model (SPEC-10)
A sample covariance of N names has N(N+1)/2 parameters; with N=200 and T=500 it is mostly noise. A factor model `Σ = B F Bᵀ + D` has K(K+1)/2 + N parameters, so it is better conditioned. More importantly, **a cross-sectional "alpha" that is really size or momentum exposure is not edge** — it is a cheaply replicable risk premium that disappears in factor drawdowns. Measuring residual IC and alpha t-stat against the model, and beating a **placebo of random same-universe portfolios**, raises the expected *incremental* Sharpe of what we promote.

### T5 — Portfolio construction v2 (SPEC-12)
We govern risk by **drawdown** (risk_appetite, the −5/−10/−15/−20% ladder) but allocate by **variance**. That mismatch means the optimiser happily accepts portfolios whose losses cluster. CVaR and CDaR are linear programs over return scenarios, so we can allocate on the same measure we're judged by; with Gaussian scenarios they reduce to min-variance, so nothing is lost when tails are normal. Constraints repaired *after* optimisation are no longer optimal and can break targets; putting factor/sector bands and an **L1 turnover budget** inside the solver turns the cost model into a hard, respected limit. Black-Litterman gives a principled bridge from scores to expected returns, shrinking alpha toward zero by its measured IC.

### T6 — Agent layer (SPEC-13)
An LLM is a signal generator with enormous degrees of freedom (prompt, model, persona, temperature) and two specific failure modes: it **remembers the future** (training contamination) and it **confabulates**. The survey's repos almost all fail one or both. The correct design treats every (agent, model, prompt version) as an ordinary strategy that must pass the same gates, feeds it a **deterministic, hashed point-in-time snapshot** (so runs are replayable and ~1000× cheaper than per-day agent loops), requires every cited fact to be **resolvable and dated before the decision**, separates **abstain** from **flat**, and restricts agent risk opinions to a **downgrade-only** channel so a hallucination can only cost opportunity, never add risk.

### T7 — Options v2 (SPEC-14)
Our IV solver needs r and q; for single stocks the true carry (dividends, borrow) is unknown and is the main reason call and put IVs disagree. Put-call parity `C − P = DF·(F − K)` holds without any carry assumption, so regressing C−P on K recovers F and DF from prices. A real chain needs an **arbitrage-free surface** (eSSVI) and, for anything path- or smile-dependent, a **stochastic-vol pricer** (Heston/Bates via characteristic functions).

## 7.5 Roadmap

Phases are ordered by §7.1. Each phase ends with its specs' acceptance tests passing and a ledger entry. Effort: S ≤ 1 day, M ≤ 1 week, L > 1 week.

| Phase | Content | Specs | Effort | Exit criterion |
|---|---|---|---|---|
| **0. Correctness** ✅ done | D1–D6 fixes: uniqueness interval; intent journal + atomic state + writer lock; fill-aware reconciliation; pending-order reservations; participation cap | 11.1, 08.1, 08.3, 08.5, 08.6 | M | Crash-point property test passes; overnight-fill scenario is clean; existing 127 tests still pass |
| **1. Measurement** ✅ done | G1 extensions (uniqueness, capacity, IC tripwires, naive vs HAC), random-control baseline, leak linter, effective-K DSR, PBO, reality check, holdout lock, artifact lineage | SPEC-11 | M | PBO on 200 noise variants ≈ 0.5; second holdout run refused |
| **2. Operations** ✅ done | Broker protocol v2 + contract tests; execution modes & approvals; risk rules; parity replay; TCA report; fault-injecting paper venue | SPEC-08 | M–L | Parity replay: daily-return corr > 0.999 over 500 sessions in CI |
| **3. PIT data** ✅ done | FactTable (C5); TET fetchers with raw archive; security master; reference/classification data; cross-source + canaries; mutation-tested validators; EDGAR client & timing | SPEC-09 | L | Restatement test: original value used before the amendment's acceptance |
| **4. Structure** ✅ done | Factor risk model; neutralisation gate G2b; CVaR/CDaR LP, risk budgeting, in-solver constraints, NCO + MP denoise, BL, no-trade band | SPEC-10, SPEC-12 | L | Planted-factor recovery corr > 0.95; bias statistic within [0.9, 1.1] |
| **5. New signals** 🟡 built; real-data verdicts pending | Fundamentals (XBRL), insider Form 4, 13F crowding — each through G1–G4 like any strategy | SPEC-09 §09.6–09.8 | L | Each signal has a ledger verdict (adopt **or** graveyard) |
| **6. Agents** ✅ done | Evidence store, snapshot/prompt cache, abstain, PIT memory, agent strategies, downgrade-only flags, grounding check, read-only MCP server | SPEC-13 | L | No agent promoted on any pre-cutoff date (enforced) |
| **7. Options v2** ✅ done | Parity forward, Black-76 IV, eSSVI, CF pricer + Heston/Bates calibration, model-free variance / VRP feature | SPEC-14 | L | Static-arbitrage checks pass on the fitted surface |
| **8. Operator surface** ✅ done | Dashboard and audited control panel over the existing sources of truth (strategies, accounts, research ledger, brief, notes) | SPEC-16 | M | Every view leaves state byte-identical; every control attempt audited |
| **9. Smart money** 🟡 17a (real-data prerequisites) and 17d (Congress trades) done; 17b, 17c, 17e specified | Real-data prerequisites (security master v2, CUSIP map, delisting-aware prices); Form 4 v2; 13F tracked-fund changes; 13D/G; Congress PTRs; composite + event study; dashboard screener | SPEC-17 | L | Each component and the composite has a ledger verdict on real, delisting-aware data |
| **10. Data providers** ✅ done | FMP and Equibles fetchers behind our own parsers; raw prices rebuilt from split-adjusted bars; schema registry for every dataset and state file | SPEC-18 | M | Every provider frame validates against the schema; split-neutral backtest across a 4:1 split |
| **11. Runs, jobs, production** ✅ done | Immutable run bundles with HTML tear sheets; scheduled jobs (launchd) with retries, alerts and housekeeping; numbered production pointer with rollback; dashboard run snapshot | SPEC-19 | M | Nightly jobs run unattended and alert on failure; `run-daily` trades only the promoted config |
| **12. Broker adapters** 🟡 built against fakes; real-account qualification pending | Shared adapter framework, then Alpaca, Interactive Brokers and moomoo behind our `Broker` protocol; client-id idempotency; venue-id positions; base-currency NAV; fills recovered on reconnect; per-venue reconciliation; moomoo open substitute measured by TCA; fake venues in CI | SPEC-20 | L | Conformance and contract suites pass over all three fakes; each venue passes paper qualification |
| **13. Market desk** ✅ done | Desk, Status, Accounts-by-broker and strategy Overview pages over a `market-snapshot` job and passive/active status checks | SPEC-21 | M | Pages render with and without data; views write nothing |
| **14. Autonomous agents** 📝 specified | Agent gateway and journal, Ops agent (tighten-only), research queue with Researcher/Analyst, Engineer/Reviewer code path with protected paths, capital policy with capped auto-live, Managed Agents runtime and scorecard | SPEC-22 | L | Idea to live-capped with no human step except the capital policy; no agent holds a loosening tool |

Phases 0–2 need no new data and no new dependencies. Phase 3 is the gate for everything that uses non-price data.

## 7.6 Architecture deltas

* **New contract C5 — Facts/events** (bitemporal, append-only; SPEC-09). C1 Panel is unchanged.
* **New contract C6 — Journal events** (`run_started … run_completed`, `order_intent`, `order_submitted`, …; SPEC-08). The decision log becomes a view over the journal.
* **New modules:** `core/persist.py`, `execution/reconcile.py`, `execution/tca.py`, `risk/rules.py`, `risk/factor_model.py`, `live/governance.py`, `live/replay.py`, `data/facts.py`, `data/secmaster.py`, `data/reference.py`, `data/adapters/sec.py`, `research/lifecycle.py`, `research/attribution.py`, `research/selection.py`, `devtools/leaklint.py`, `models/expected_returns.py`, `agents/` (L3), `options/forward.py`, `options/surface.py`, `options/cf.py`.
* **Dependency rule unchanged:** agents live at L3 and may import only L1–L2; nothing at L6/L7 imports `agents/`.
* **New ADRs:** ADR-11 write-ahead journal for all broker side effects; ADR-12 bitemporal facts keyed by source document; ADR-13 scipy `linprog(highs)` for LP allocators — cvxpy only as an optional extra; ADR-14 the factor risk model is built in-house (no open Barra-style library found); ADR-15 agents are strategies (same gates, trial-counted), with no execution tools.

## 7.7 What we deliberately do NOT adopt (from the survey)

| Idea | Seen in | Why not (first principles) |
|---|---|---|
| LLM decides quantity / sends orders | IBKR-AIHedge, AutoHedge, agent-hedgefund | Unbounded error term; violates R5 (hard limits outside models) |
| LLM "risk manager" as a guardrail | AutoHedge, TradingAgents | A guardrail must be deterministic and fail closed |
| Bull/bear debates in the production path | TradingAgents, vn-stock, Aegis Flux | No evidence it beats one grounded call; 4–15× cost; consensus drift |
| Famous-investor personas | ai-hedge-fund v1 forks | Unfalsifiable; adds DoF without mechanism |
| Agent memory without a date bound | TradingAgents | Feeds realised future returns into past decisions |
| "Latest restated value" fundamentals | OpenBB `_dedup_latest_filed`, Equibles amendments | Look-ahead by construction |
| Dating 13F at period end / Form 4 at signature date | OpenBB, 13F trackers | ~45-day / ~2-day look-ahead |
| Copy-trading 13F | 13F trackers, AI-Trader | Positions are ≥45 days stale; crowded |
| qlib storage/server/MLflow stack | qlib | Heavy; our Parquet+ledger suffices at daily frequency |
| Instant, cost-free shadow fills | ml4t-live shadow | Inflates the very evidence used for promotion |
| Fill-on-touch limit orders, same-bar fills | several backtesters | Optimistic fills = fake alpha |
| Alpha101 as ready-made alpha | toraniko report | Median Sharpe 0.52 pre-cost, survivorship-biased universe |
| Automated factor mining / retirement | alpha-skills | Full-sample mining is p-hacking; retirement needs a human |
| Tree-based vol models as default | volatility-forecasting | Not significantly better than GJR-GARCH in its own tests |
| Riskfolio-Lib / OpenBB as runtime dependencies | — | Large surface and (OpenBB) likely AGPL; re-implement the few pieces we need, use them as test oracles |
| efinance | efinance | Disables HTTPS verification; hijacks the global exception hook |
| "79.2% win rate" short-put claims | options-premium-selling-dashboard | A fair-priced 20-delta, 35-day put wins ~80–82% with **zero** edge; win rate is not evidence |
| Remote "SKILL.md" self-registration | AI-Trader README | Prompt-injection pattern; treated as data, not acted on |

## 7.8 Traceability

Every proposal in the six reviews is mapped below to adopt (→ spec §), defer, or reject. Proposal IDs refer to the review files (`A-P3` = agent review, proposal 3).

| Spec | Adopted proposals |
|---|---|
| SPEC-08 | B-P1 journal/atomic/lock · B-P2 broker v2 · B-P3 fill-aware recon · B-P4 modes & approvals · B-P5 reservations & rules · B-P6 participation cap · B-P7 parity replay · B-P8 TCA · B-P11 fault-injecting venue · B-P12 decorator chain · B-P13 paper-qualification gate · E-P15 `SUBMIT_UNKNOWN` · A-P11 HALT sentinel · F-P5 hardened adapter |
| SPEC-09 | E-P1 FactTable · E-P2 TET fetchers · E-P3 EDGAR · E-P4 XBRL · E-P5 Form 4 · E-P6 13F · E-P7 security master · E-P8 consensus/canaries · E-P9 mutation-certified validators · E-P10 raw-preserving repairs · E-P12 series "cut" metadata · C-P5 PIT classifications · B-P14 · F-P1 · F-P11 calendars · A-P12 partial-bar guard |
| SPEC-10 | C-P4 factor model · C-P6 neutralisation gate · F-P3 |
| SPEC-11 | C-P1 uniqueness fix · C-P2 G1 extensions · C-P3 leak linter · C-P7 effective-K/PBO/RC · C-P8 lifecycle lock · C-P9 lineage · C-P10 forecast harness · C-P12 regime-overlay eval · C-P13 decay monitor · A-P7 random control · B-P9 recorder · B-P10 window metadata · D-P13 pre-registration · D-P14 baseline-adjusted hit rate · E-P13 smoothing diagnostics · F-P2 causality fuzz · F-P6 · F-P8 hash-chained manifest |
| SPEC-12 | D-P1 CVaR/CDaR · D-P2 risk budgeting · D-P3 in-solver constraints · D-P4 NCO/HERC/MP · D-P5 Black-Litterman · D-P11 hysteresis regime state machine · D-P12 bootstrap Kelly · C-P14 no-trade band · F-P4 |
| SPEC-13 | A-P1 evidence store · A-P2 snapshot/prompt cache · A-P3 abstain · A-P4 PIT memory · A-P5 agents as strategies · A-P6 downgrade-only · A-P8 grounding · A-P9 contamination measurement · A-P10 mandate · A-P13 dispersion shrinkage · A-P14 cost accounting · E-P11 read-only MCP · F-P10 |
| SPEC-14 | D-P6 parity forward · D-P7 eSSVI · D-P8 CF pricers · D-P9 model-free variance/VRP · D-P10 Greeks harness |
| Deferred | C-P11 Alpha101 operator library (after SPEC-10) · E-P14 intraday Parquet layout · F-P7 strategy replication backlog (becomes a ledger backlog, not a spec) · F-P13 futures/perp instrument schema |
