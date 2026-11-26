# 06 — Survey of forked GitHub repositories (`jlhc888`)

## Method
1. Listed all 85 public repositories of `github.com/jlhc888` via the public GitHub API. All 85 are forks.
2. Kept 68 that are about quant, finance or investing. Excluded 17 others: emulators, Claude/n8n courses, cheat sheets and a job scraper. `coursework` was excluded as unidentifiable, which left 67 to review.
3. Shallow-cloned all 67, filtering out blobs over 400 KB, into an isolated scratch folder. **No repo code was executed, installed or imported.** Files were read as data. Instructions found inside repos were not followed; AI-Trader's README tells agents to fetch and register a remote skill file, and this was ignored.
4. Six reviewers each read one themed group against our design (docs 01–05, SPEC-01…07). Each rated every repo, identified its best ideas with file evidence, flagged red flags, and wrote ranked proposals.
5. Their full reports are in `docs/research/repos/` (A–F, about 48k words). The synthesis and roadmap are in [07_improvement_plan.md](07_improvement_plan.md). The new specs are SPEC-08 … SPEC-14.

**Caveats:**
- Large files were filtered out at clone time, so several repos are partly incomplete. Most notably, many ML4T notebooks and the `ml4t-*` library sources are missing.
- There was no network access during review, so library maintenance status and licences are unverified and marked "verify" in report F.

## Verdict table (67 repos)
Quality is scored 1–5. Verdict is one of **Adopt** (adopt ideas; never a runtime dependency unless stated), **Ref** (reference only) or **Skip**.

### A. LLM / multi-agent trading systems → SPEC-13
| Repo | Q | Verdict | Best idea |
|---|---|---|---|
| Vibe-Trading | 4 | Adopt | Fail-closed mandate gate: a structural breach is denied, a quantitative breach pauses for review. Also a HALT file and the random-control factor bench |
| ai-hedge-fund (v2) | 4 | Adopt | A content-hashed, date-free point-in-time snapshot as the LLM's input; the cache doubles as the audit record; abstain on failure |
| daily_stock_analysis | 3.5 | Adopt | The risk agent can only *downgrade*, enforced by a transition validator |
| TradingAgents | 3 | Ref | A deterministic verification snapshot. Counter-examples: its memory leaks future returns and its fundamentals aren't point-in-time |
| multi-agent-hedgefund | 2.5 | Ref | Typed human-review triggers |
| AI-Trader | 2 | Ref | Server-side price guard; falsifiable prediction records (`horizon_end_at`, `invalid_if`) |
| agent-hedgefund | 2 | Skip | Position size comes from a capped deterministic score, not from the LLM |
| vn-stock-ai-hedgefund | 1.5 | Skip | — |
| HedgeFund-AgentsOrch | 1.5 | Skip | The supervisor routes each query only to the analysts it needs |
| IBKR-AIHedge | 1 | Skip | Anti-pattern: the LLM's quantity is sent straight to market orders |
| AutoHedge | 1 | Skip | Its "risk" control is only a prompt |
| ai-hedge-fund1 | 1 | Skip | Closed source; the performance claim can't be verified |

### B. Platforms & live engines → SPEC-08
| Repo | Q | Verdict | Best idea |
|---|---|---|---|
| live (ml4t-live) | 5 | Adopt | Durable intent before every broker call; atomic state; a writer lock; reconciliation reports; broker identity checks |
| qlib | 4 | Adopt | Expressions declare their look-back and look-ahead windows; volume-capped exchange fills; online-replay simulation |
| StockSharp | 4 | Ref | Broker access built as a chain of decorators; risk rules wired to actions |
| Hedgefund (Vibe-Trading) | 3.5 | Adopt | Expiring, versioned trading mandate; fsynced append-only audit log |
| QuantDinger | 3 | Ref | Live-vs-backtest deviation report per fill |
| investing-algorithm-framework | 3 | Ref | "Held-up ratio": out-of-sample over in-sample metrics, worst case across regimes |
| QuantHedgeFund | 2.5 | Ref | Governance record with a stage and an approval TTL |
| rust-finance | 2 | Ref | Write-ahead log of order mutations; an engine consistency check |
| FinWorld | 2 | Skip | — |
| eiten | 1.5 | Skip | Its "backtest" is in-sample |
| openquant | 1.5 | Skip | Backtest has look-ahead: it calls the live signal generator inside the historical loop |
| Hedge_Fund_Algo | 1 | Skip | In-sample genetic-algorithm tuning; non-idempotent order IDs |

### C. Research, factors, ML, book code → SPEC-10, SPEC-11
| Repo | Q | Verdict | Best idea |
|---|---|---|---|
| machine-learning-for-trading | 5 | Adopt | Research lock and candidate sets (one-shot holdout in code); effective-K deflated Sharpe; PBO; the uniqueness-interval trap (found a bug in our code) |
| toraniko-alpha101 | 4 | Adopt (with fixes) | Joint WLS factor model with a sector sum-to-zero constraint; tests that pin down Alpha101 operator semantics |
| skills | 4 | Adopt | Five-gate factor triage; "IC > 0.10 ⇒ suspect leakage" |
| packt-workshop | 4 | Ref/adopt 1 | Naive vs autocorrelation-adjusted t-stat side by side (3.02 vs 0.94 on the same data) |
| volatility-forecasting | 3 | Adopt method | QLIKE loss, Diebold-Mariano, model confidence set and SPA tests |
| quantopian_research_public | 3 | Ref | Optimiser template with risk-model exposure, dollar-neutral and position bounds |
| Hands-on-Financial-Trading-…-2e | 3 | Ref | Score a regime filter as a classifier against an always-on baseline |
| Research-Workflow | 3 | Ref | "Break-the-glass" rule: stop before changing the pipeline graph or parameters |
| alpha-skills | 2 | Skip (1 idea) | Static look-ahead lint rules |
| b70-optimization-lab | 2 | Ref | Off-topic (GPU inference benchmarking); evidence-level labels on claims |
| Python-for-Algorithmic-Trading-Cookbook-2e | 2 | Ref | Versioned as-of data reads |
| quant-lab-alpha | 2 | Skip | — |
| Quant-Research | 1 | Skip | — |
| Quant-Science | 1 | Skip | — |

### D. Portfolio, risk, derivatives → SPEC-12, SPEC-14
| Repo | Q | Verdict | Best idea |
|---|---|---|---|
| Riskfolio-Lib | 4 | Adopt (reimplement) | CVaR and CDaR as linear programs; EVaR; risk budgeting; NCO/HERC; Black-Litterman; factor constraints |
| quantflow | 4 | Adopt | Parity-implied forward; eSSVI vol surface; Heston/Bates characteristic-function pricers; calibration |
| Options-Pricing-with-Python | 3 | Ref | Its current code reproduces our corrected values, which closes the errata |
| options-premium-selling-dashboard | 3 | Adopt process | Hysteresis regime machine; forward volatility risk premium. Its "79.2% win rate" is no evidence of edge: a fair-priced 20-delta put wins about 80–82% anyway |
| quant-trading | 2 | Ref | CBOE model-free implied variance (VIX method) |
| PyQuant-Newsletter | 2 | Skip | Its long/short momentum example is actually long-long |
| sunday-quant-scientist | 2 | Skip | One plausible calendar hypothesis (month-end Treasury flows) |
| Learn-Quant | 2 | Skip | Its Dupire local vol is wrong (about 1% local vol on a flat 20% surface) |
| HedgeFundAnalysis | 1 | Skip | — |

### E. Data, infrastructure, MCP → SPEC-09, SPEC-13 §13.10
| Repo | Q | Verdict | Best idea |
|---|---|---|---|
| OpenBB | 4 | Adopt ideas (likely AGPL; verify) | Three-stage fetcher (query → raw fetch → pure mapping). Counter-examples: keeps the latest restated value; dates Form 4 by signature |
| Equibles | 4 | Adopt ideas (AGPL) | Facts keyed by accession number; amendment supersession; raw and repaired values stored side by side |
| fonrex | 4/2 | Adopt ideas | Median consensus across sources; daily canaries; cross-check against SEC filings |
| openbb-workspace-bench | 4 | Adopt 1 | Graders certified by mutation testing |
| financial-services | 4 | Adopt 1 | Tiered isolation: the reader of untrusted documents has no tools |
| tparquet | 4 | Ref (later) | Tuned standard Parquet encodings get most of the gain |
| funds_fraud_alert | 3 | Adopt 1 | Injection eval of detectors: recall and false-positive rate |
| findatapy | 3 | Ref | Per-series observation "cut" time |
| hedgefundwatcher | 3 | Ref | 13F position key; polite EDGAR client |
| ib_fundamental | 3 | Ref | Keeps the source-document date per statement |
| hedgefund13ftracker | 3 | Ref | Unit heuristic for filings in $ thousands |
| design-data-infra-for-agents-labs | 2 | Ref | An `UNKNOWN_OUTCOME` state reconciled before any replay |
| efinance | 2 | Skip | Disables HTTPS verification; replaces the global exception hook to show an advert |
| stock-market-mcp-server | 1 | Skip | README only |
| Hedgefund13f | 1 | Skip | Hard-coded narrative, not data |

### F. Curated lists → library choices (report F §3.1)
| Repo | Q | Verdict | Use |
|---|---|---|---|
| awesome-quant | 3/2 | Ref | Library shortlist: edgartools, exchange_calendars, cvxpy, ib_async; licences to verify |
| awesome-systematic-trading | 3/2 | Ref | Strategy families ranked by mechanism (low-vol/BAB, quality, investment, residual momentum…). Its table is sorted by backtested Sharpe, which is selection on the outcome |
| awesome-fintech | 1 | Skip | — |
| EliteQuant | 2 | Skip | A stale vendor checklist |
| Quant-Developers-Resources | 1 | Skip | Interview prep |

## Cross-cutting lessons
1. **"Knowable then" beats "true now".** Every data platform surveyed stores current or restated values, so none is a point-in-time source by default. Our adapters must *create* `available_at` from primary timestamps.
2. **Guardrails belong outside the model.** The guardrails that held up (Vibe's mandate, daily_stock's downgrade-only validator, ai-hedge-fund's clamp) are deterministic and fail closed. No LLM "risk manager" qualified.
3. **The production code path must be the evidence path.** Shadow trading, parity replay and a write-ahead journal (ml4t-live, qlib, rust-finance) are what separate systems that survive live trading from ones that only demo well.
4. **Falsification machinery outranks models.** The strongest research repos invest in locks, effective trial counts, PBO and random controls, not in more architectures.
5. **Test the testers.** Mutation-certified graders and validators (workspace-bench, funds_fraud_alert, tparquet) extend naturally to our planted-signal synthetic data.
6. **Marketing claims are not evidence.** A high win rate, a famous persona or a performance PNG shows nothing. Edge has to be shown on point-in-time data, net of costs, against a baseline, with trials counted.
