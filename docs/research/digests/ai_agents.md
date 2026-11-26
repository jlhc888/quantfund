# Digest: *Building AI Agents for Finance* (Dupouy & El Mofatiche)

Read for: a Python quant hedge-fund system where LLM agents are an optional research and oversight layer (research analyst, investment committee and debate, risk review, RAG over filings) and never execute trades without deterministic risk gates. All 12 chapters were read. Prose was read closely and code skimmed; Chapters 4, 7, 8, 10, 11 and 12 were read in full. Everything below is paraphrased.

---

## 1. Thesis in 5 bullets

1. **The model is a component; the system is the product.** Reliability comes from the harness around the LLM: deterministic tools, schemas, budgets, guardrails, traces, versioning and evaluation. It does not come from model size. Most production incidents come from infrastructure (missing timeouts, unbounded loops, untracked prompt edits), not from the model getting less clever.
2. **Push everything computable into code, and let the LLM reason over verified inputs.** Data fetching, ratios, indicators, verdict thresholds, rating tables, validation and risk limits belong in deterministic Python. The LLM interprets, synthesises and relays pre-computed verdicts word for word. Deterministic validation beats LLM verification for facts.
3. **Specialisation plus composition beats one smart agent, but only when the work is separable.** Committees of narrow analysts, an adversarial debate layer stacked on top, and hierarchical risk teams work because each agent has a focused context and a clear role. Tightly coupled ("reciprocal") work should stay in a single agent. Every extra agent has to earn its place with a measured gain.
4. **Hard constraints sit outside the model's reasoning.** Compliance and risk have a hard-coded veto (Compliance > Risk > PM > Trading). Permissions are enforced in the harness, not the prompt. A failed risk or compliance check halts the workflow and never "degrades gracefully". Consequential actions need human approval. The agent is the *object* of the control, not one side of it.
5. **Evaluation and observability are the regulatory product.** You need reproducible evidence: stratified golden sets, LLM judges calibrated against human labels, trajectory assertions, scorecards gated on catastrophic metrics, drift detection, shadow-then-canary deployment, and append-only audit records. Without these, quality regressions show up months late in business metrics (the book's Klarna example).

---

## 2. Chapter-by-chapter

### Ch 1: What are AI agents?
- **Core ideas.** LLM limits are knowledge cutoff, hallucination, no access to private data, and sensitivity to training-data quality. Remedies form a spectrum: prompting (zero-shot, few-shot, chain-of-thought, "let's think step by step"), then fine-tuning (static and quickly stale; PEFT/LoRA), then RAG (single-step, can't plan), then agents. An agent is goal-driven, plans, calls tools, acts over several steps and corrects itself.
- **Reasoning vs non-reasoning models.** Use fast non-reasoning models for low-latency summaries and reasoning models for multi-quarter analysis. Treat model lists as perishable snapshots.
- **When to use agents.** Start with the simplest thing that works: an LLM call plus tools or retrieval, then a deterministic workflow, then an autonomous agent. Build block by block, starting with highly specialised agents. Each step up adds latency and cost.
- **Concrete pattern.** The system prompt asks for strict JSON with fixed keys (an earnings summary with company, quarter, revenue, EPS, guidance, highlights[], risks[], outlook). The agent loop: the model decides to call a tool, the SDK runs it, the result is injected back, the model reasons again, and it produces a final answer. Price lookup shows tools defeating the knowledge cutoff.
- **Assets.** Finance models (FinBERT, FinGPT, BloombergGPT, InvestLM). Benchmarks (Financial PhraseBank, FinQA, ECTSum, FiQA).

### Ch 2: Design patterns
- **Taxonomy.**
  - Capability patterns: tool use, memory, RAG.
  - Reasoning patterns: planning, ReAct, CoT, self-consistency.
  - Quality patterns: reflection, LLM-as-judge, guardrails.
  - Orchestration patterns: sequential, and others later.
- **Planning variants.**
  - Plan-then-execute: full plan first.
  - Plan-and-execute: partial plan, revised from observations.
  - Hierarchical: strategic, then tactical, then operational plans.
  - Planning + ReAct: one Thought-Action-Observation loop per plan step, replanning when something surprising appears (e.g. a debt spike adds a cash-flow step).
  - Planning + reflection: critique the plan before executing it.
- **Self-consistency.** Sample N chain-of-thought paths and take a majority vote (e.g. 3 of 5 say "positive earnings surprise").
- **Memory.**
  - Working memory: the session; the SDK uses SQLiteSession.
  - Long-term episodic memory: past trajectories plus an LLM-extracted summary of what worked and what didn't. Stored as an embedding (Chroma) *and* as JSON metadata for filtering, retrieved by similarity and injected into the prompt.
  - Semantic memory: facts and business rules, e.g. "max equity 75%".
  - Procedural memory: workflows. Prefer procedures the firm has documented, because a learned procedure can reinforce bad habits.
  - RAG only reads; tools may write to memory.
- **Quality patterns.**
  - Evaluator-optimizer: a searcher agent plus an evaluator that returns `{feedback, score: successful|unsuccessful}`, with `max_iteration=4` as the termination criterion.
  - Metric-based judging: DeepEval/RAGAS scoring faithfulness, relevance and completeness.
  - Four guardrail types: input (scope mismatch), output (leaked confidential data), tool-argument (Google ADK) and task-level (CrewAI, between steps).
- **Sequential orchestration lab.** Retrieval agent, then analysis agent (rates strong/neutral/weak with evidence, JSON), then decision agent (Buy/Hold/Sell, reasoning, and a **watchlist of metrics whose change would flip the decision**). The lesson: the LLM slipped its own knowledge into supposedly ratio-only risks. Constrain prompts and ground claims.
- **Context engineering.**
  - Context contents: user input, identity and system prompt, tool descriptions, memory, knowledge, descriptions of other agents, structured state, and plans.
  - Selection: specialised agents, plus "workflow engineering" (deciding when to call the LLM and when to run deterministic code).
  - Compression: summarise, truncate, or flush to long-term memory at a threshold (e.g. 40k tokens).
  - Isolation: per-agent contexts and session state.
- **Memory maintenance.** MemoryBank-style hierarchical summaries. Decay modelled on the Ebbinghaus forgetting curve, with reinforcement on recall and salience weighting. Keep any user profile explicit and correctable.

### Ch 3: Framework survey and selection
- **Table stakes.** Every framework offers the ReAct loop, state, retries, sequential/parallel/conditional/human-in-the-loop flows, RAG, input sanitisation, output schemas, rate limiting, and logging/tracing/metrics. MCP (tools) and A2A (agent-to-agent) are converging as interop standards.
- **Frameworks and their best fit.**
  - **LangGraph:** graphs, loops, human-in-the-loop checkpoints; observability is paid (LangSmith).
  - **Google ADK:** LlmAgent, workflow agents, CustomAgent (pure Python for deterministic calculations and rules), shared memory pool, agents-as-tools.
  - **CrewAI:** role/goal/backstory; Flows mix code with crews; well suited to committee prototypes.
  - **AutoGen:** in maintenance mode, succeeded by the Microsoft Agent Framework. Group chats; logs read like meeting minutes; about 10× the tokens.
  - **OpenAI Agents SDK:** agents-as-tools, handoffs, sessions, parallel guardrails, tracing.
  - **PydanticAI:** schema-first, retries on validation failure; works as a validation backbone.
  - **Mistral:** open weights, on-premises, EU sovereignty.
  - **smolagents:** code-first.
  - **Claude Agent SDK:** Skills, MCP, subagents with restricted tools, hooks, computer use.
  - **LlamaIndex:** data-centric, event-driven workflows.
- **Selection method.**
  1. Define the target workflows.
  2. Set tolerances: latency SLA, grounding bar, residency, audit.
  3. Score candidates on nine weighted dimensions. D3 (compliance/audit) and D7 (safety/governance) weigh most for regulated units; quant R&D shops up-weight complexity, data, experimentation and cost.
  4. Prototype a "hello world" P/E-comparison task in 2–3 frameworks, then run a 4–6 week pilot.
  5. Document the trade-offs.
- **Governance checklist.**
  - Every claim traceable to a stable source ID.
  - PII policy.
  - Least-privilege tool allow-lists.
  - Immutable logs with time-synced IDs.
  - Mandatory human approval before trading or compliance actions.
  - An evaluation harness (adversarial, red-team, regression and drift tests).
  - Fallbacks and a kill switch.
  - Cost guardrails: per-job budgets, concurrency caps.
  - An approved-model register with a tested substitution protocol.
  - EU AI Act classification.
- **Anti-patterns.** "Everything is an agent"; RAG without citations; no schema at system edges; a single-vendor dead end; skipping human approval.
- **Hybrid stack.** LlamaIndex ingests, LangGraph orchestrates, PydanticAI validates, and a thin model adapter lets you swap providers.
- **Token cost drivers and levers.**
  - Six drivers: per-step tokens, hidden framework templates, context growth, tool-call overhead, model choice, and parallelism.
  - Measured: the same task took about 2–3k tokens as a single agent and about 28k in an AutoGen team.
  - Levers: tier models; compress context; use prompt caching (50–90% off cached input); use batch APIs (~50% off); cache at the application level; set per-agent budgets with alerts.

### Ch 4: Fundamental-analysis multi-agent system (key)
- **Why multi-agent.** It avoids context pollution, gives each agent clear instructions, allows parallel work, makes each part testable and debuggable, and separates concerns.
- **Roles map to a research team.** The agents do the mechanical execution; the human remains the investment committee.
  - **FinancialDataAgent**, the junior analyst. Tools: income statement, balance sheet, cash flow, key ratios.
  - **NewsAndSentimentAgent**, the news desk. Output: five-level verdict, catalysts, bearish risks, material risk flags (regulatory, lawsuits), confidence and a raw source list. "Signal over noise."
  - **RiskAgent**, the risk manager. Deliberately sceptical. Output: a risk register with category and severity (low/med/high/critical), a stress test, vulnerabilities, and a verdict (LOW/MODERATE/ELEVATED/HIGH). It may not use generic "macro uncertainty" unless it is tied to a company-specific weakness. It shares tools with the other agents but reads the data through a different lens.
  - **ValuationAgent.** Two methods:
    - A DCF: five-year FCF projection, WACC discounting, Gordon terminal value, minus net debt.
    - Weighted peer multiples: forward P/E 30%, EV/EBITDA 25%, trailing P/E 20%, P/S 15%, P/B 10%.
    - Both map to five levels at ±15% / ±30% thresholds. Confidence comes from how well the two methods agree. The agent must justify any departure from baseline assumptions, because DCF moves 20–30% on small input changes.
  - **ReportWriterAgent.** No tools; synthesis only. Uses a **deterministic rating table** (valuation verdict × risk verdict → rating; e.g. significantly overvalued + elevated risk = STRONG SELL) and relays upstream verdicts word for word.
  - **OrchestratorAgent.** Calls the specialists as tools (`.as_tool()`) rather than handing off, so it keeps control and can call in parallel. Phase 1 runs the three data agents in parallel, phase 2 runs valuation, phase 3 runs the report writer. It never skips a step, carries on if a sub-agent errors, and returns the writer's output unchanged.
- **Prompt structure for each agent.** Role, then an explicit ordered list of tool calls, then fixed output sections. Grounding rules: every statement backed by a tool number, no editorialising, sections self-contained, and missing data stated explicitly.
- **Tool rules.** Return JSON. Return errors as JSON rather than raising. Keep tools stateless. Derive schemas from type hints and docstrings. Put an in-memory cache on shared tools. Per-headline sentiment is three levels; only the aggregate uses five.
- **Cost.** 30–60 seconds, 15–25k tokens, about $0.15–0.25 per company.
- **Lessons learned (highly reusable).**
  1. LLMs shouldn't classify values they didn't compute. Move classification into the tool and have the LLM relay it.
  2. Instructions placed *after* the output they govern get ignored. Put the rating table and its derivation at the top.
  3. Make each section self-contained.
  4. LLMs add unsourced editorial ("enhances shareholder value"). Forbid it and relay upstream verdicts verbatim.
  5. Cache shared tools.
  6. Verify parallelism from traces (all CALLs should appear before any OUTPUT).
  7. Write chain-of-thought into the instructions; it is what produces the correct behaviour.
- **Humans vs agents.** Humans check assumptions and reconcile conflicts (e.g. bullish sentiment alongside a STRONG SELL), and stay accountable.
- **Suggested extensions.** Persist reports and add a HistoricalComparisonAgent. Add human-in-the-loop confirmation of DCF assumptions. Add a PortfolioAgent that ranks names on a composite score. Swap data providers by changing only the tools.

### Ch 5: Deep search (deep research)
- **The loop.**
  - **Plan:** subtasks with explicit dependencies and measurable outcomes.
  - **Execute:** the right tool per subtask, with a scratchpad.
  - **Validate:** consistency, completeness, reasonableness, and gaps.
  - **Synthesise or replan:** gaps are appended to the question, with at most 2 replans. A partial run still produces a report, with reduced confidence.
- **Components.** Planner, tool executor, context manager, validator, synthesiser, scratchpad (also the audit trail). Pydantic contracts: `SubTask`, `ResearchPlan`, `CompanyMetrics`, `ValidationResult(errors, warnings, gaps)`, `ResearchReport(... confidence)`. Validation warnings are passed to the synthesiser so the report admits data problems.
- **Three architectures.**
  - Single ReAct agent: context overflows.
  - Specialised multi-agent (Dexter): planner, action, validation and answer agents; one `financial_search` meta-tool routed by a cheap classifier; JSONL scratchpad for audit; keeps only the 5 most recent tool results.
  - Deep orchestrator (AI Alliance): MCP, a task dependency graph, deterministic verification and replanning only on failure.
- **AI Alliance's three iterations.**
  - Naive: hallucinated whenever tools errored.
  - Over-engineered: LLM verifiers, dynamic roles, prompt rewriting. *Worse*; the verifiers approved hallucinated numbers.
  - Right-sized with deterministic checks: worked.
- **Validator checks.** Margins within plausible ranges; operating margin ≤ gross margin; P/E ranges; no extreme growth figures; every ticker covered.
- **Financial data is "adversarial".** Table parsing, footnote markers, (1,234) negatives, unit changes mid-table, and **fiscal-period normalisation to calendar quarters** (a silent error source). Fintool estimates normalisation at about 80% of the engineering. Remedies: use APIs rather than scraping; attach confidence scores to extracted values and send low-confidence ones to a human; normalise units and periods early in code; cache aggressively (filed data never changes); give the LLM clean data.
- **Production lessons (Fintool).**
  - A sandbox per session (ABAC).
  - Research methodologies written as Markdown "skills" by domain experts.
  - S3 as the source of truth.
  - Temporal for long-running tasks.
  - About 2,000 evaluation cases run on every PR; the PR is blocked if scores drop more than 5%.
  - Model routing (small vs large model) saves 60–70%.
- **Evaluation.**
  - Dimensions: factual accuracy against a database, a completeness checklist, structural rigour (LLM judge), citation quality, internal consistency.
  - FinDeepResearch benchmark: polished structure and factual accuracy trade off against each other.
  - Practice: a 20–30 question golden set; check numbers first; judge qualitative aspects with an LLM; block regressions.
- **ai-hedge-fund personas** (Damodaran, Graham, Ackman, Wood, Burry, Munger), synthesised by a portfolio manager: several perspectives beat one.

### Ch 6: Reasoning paradigms (Claude, earnings-week desk story)
- **Self-refine.** One model plays generator, feedback giver (an investment-committee reviewer) and refiner. A `NO_FURTHER_FEEDBACK` sentinel ends the loop; use 3–4 iterations at most, since gains come in the first 1–2. Keep all three prompts on the same sections and data, pass the history, and keep the thesis/feedback history as an audit trail. Blind spots persist because the critique never leaves the model.
- **Self-consistency.** N=5 paths at a fixed sampling distribution. Parse a contract line such as `RECOMMENDATION: X`. Return the label **plus the vote distribution** (a confidence signal) and the traces. A 3–2 split warrants human review. Only works for closed label sets, costs N×, and gives no protection against shared bias: the majority can be confidently wrong.
- **ReAct.** Claude Agent SDK with in-process MCP tools (valuation ratios, sector median P/E with sample size, balance sheet). `allowed_tools` is the hard access boundary. A concise prompt beats an over-prescriptive one. The trace (THOUGHT/ACTION/OBSERVATION) is as important as the answer.
- **CRITIC.** Draft, verify with external tools, critique, correct. In finance, draft with ReAct or RAG and run CRITIC as an independent verification layer, possibly with a different model and different tools (e.g. checking a morning briefing's price, revenue and dividend against market data). The critique trail is itself an audit artefact.
- **Reflexion.** Actor, evaluator and self-reflection model. Lessons are stored as plain-language memory ("negative working capital isn't a red flag for retailers with strong supplier terms"). Compliance can review, edit and delete them.
- **Tree of thoughts (ToT).** Decompose, generate n candidates in one call, score each with justification (JSON schema), then beam/BFS over the top k. Example: a two-level pre-earnings NVDA hedge, choosing the instrument first and then sizing within each branch, scored on protection, cost and basis risk.
- **LATS.** Monte Carlo tree search over ReAct trajectories: UCT selection, one-shot expansion into k distinct candidates, scoring by a "trade-evaluator" skill (1–10), backpropagation, and reflection on the best failed trajectory. Example: trimming tech exposure to a target.
- **Choosing a paradigm.** Choose per agent. A research agent might use ReAct plus reflexion; a decision agent might add self-consistency voting. Human-in-the-loop checkpoints remain.

### Ch 7: Multi-agent systems and architectural styles (key)
- **When multi-agent pays off.**
  - Single agents hit context overflow, *conflicting objectives* (one prompt can't be both a return-maximiser and a risk manager), latency, and limits on depth of expertise.
  - Evidence for: Anthropic's multi-agent research setup scored +90.2% on breadth-first research tasks, largely because it spent more tokens.
  - Evidence against: Cognition argues for a single agent on tightly coupled work. The MAST study lists 14 failure modes (system design, inter-agent misalignment, weak verification) and often finds minimal gains.
- **Coupling test.** Thompson's interdependence types: pooled (merge independent outputs) and sequential parallelise well; reciprocal means keep it in one agent. Also check the communication-to-computation ratio.
- **Rule for adding agent N+1.** It needs a separable subtask, a domain prompt that would otherwise dilute other agents, and a measured gain that justifies its token cost.
- **Patterns vs styles.** Design patterns describe how an individual agent thinks; architectural styles are the org chart.
- **Seven styles.**
  1. **Sequential.** Auditable and replayable; no parallelism; can't adapt (keeps going even if the stock is delisted).
  2. **Orchestrator–worker.** Stateless workers that never talk to each other, so routing is auditable. The leader is a single point of failure.
  3. **Hierarchical.** E.g. a CRO over market, credit and operational risk leads, each with its own context. A weak sub-leader silently degrades its whole subtree.
  4. **Peer-to-peer debate.** Real debate needs rebuttal rounds; ai-hedge-fund is really parallel agents plus an aggregator. Consensus options: majority vote, weighting (by confidence, domain or *historical accuracy*), structured debate with a synthesiser, or iterating to convergence. Risks: circular arguments, deadlock, groupthink when the models are similar.
  5. **Parallelisation.** Sectioning (split the work) vs voting (run it twice). **Cross-model verification:** if two models disagree on a number (15% vs 12%), trigger validation. Needs timeouts and handling for partial failure.
  6. **Evaluator–optimizer.** For strategy code, ground the evaluator in *executable backtest metrics*; an LLM-only critic approves broken strategies. 2–4 iterations; a cheap generator with an expensive evaluator.
  7. **Contract-net.** Agents bid with a confidence score; LLM self-confidence is poorly calibrated, so add a fallback for when nobody bids.

  Also mentioned: microservices, A2A, blackboard.
- **Hybrids.**
  - Hierarchical + parallel: a **data-snapshot agent freezes inputs** so every risk agent sees the same point in time (like transaction isolation).
  - Sequential + classifier routing.
  - Single agent that escalates to a multi-agent team only for hard cases.
- **Phased evolution.** Single agent → routing → specialists → coordination → QA evaluators.
- **Communication.** Message passing (every message loggable) vs shared state (tight coupling, race conditions). Always log the **reason for each handoff**, as part of the audit trail.
- **Conflict resolution.**
  - Hierarchical: compliance veto (Compliance > Risk > PM > Trading).
  - Policy-based: e.g. max 5% of NAV per position, leverage under 2×, enforced as guardrails.
  - Negotiation: e.g. sizing 10k vs 3k shares settles at 5k with a tighter stop.
  - Game-theoretic: score competing allocations on return, Sharpe, max drawdown and tail risk.

  The first two cover hard limits; the last two cover discretionary calls. Rate limits and compute go to token buckets and priority queues (compliance first), not LLM negotiation. Allocating risk budget across strategies may use a mediator.
- **Domain map.**
  - Trading: parallel committee + debate, with a risk-officer veto.
  - Risk: hierarchical + parallel on a consistent data snapshot.
  - Compliance: sequential with guardrails at every stage.
  - Research: peer perspectives.
  - Portfolio optimisation: parallel generation + evaluator.
- **Production.**
  - **Trace every interaction:** timestamp, agent, input, output, tool arguments and results, tokens, handoff reason. Propagate a **correlation ID** through every handoff, tool call and retry, and use OpenTelemetry (Langfuse, Phoenix).
  - **Error handling:** retry with backoff (at most 3, read-only tools only); fallback agent on a smaller model; graceful degradation that flags gaps; circuit breaker.
  - **Side effects:** classify every tool as read-only or side-effecting. Use idempotency keys and checkpoint so a replay skips completed steps; a timeout after a fill must not cause a duplicate order.
  - **Risk and compliance failures halt the workflow.**
  - **Context:** context editing, file-based memory tools, capped tool responses (2–3 years of history, not 20), sub-agents returning 500–1,000-token summaries ("summarise, then synthesise").
  - **Cost:** an agent uses about 4× the tokens of a chat; a multi-agent system about 15×. Levers in order: prompt caching (byte-identical prefixes), model tier per agent (40–60% saving), pruning agents via a classifier, sharing tool results through state, per-agent token budgets.
  - **Testing at four levels** (unit, integration, end-to-end, adversarial) using fixtures, pinned models and assertions on invariants (every metric scored; overall score consistent with the parts).
- **Anti-patterns.** Over-agentification (deterministic work belongs in tools); parallelising tasks that depend on each other; ignoring the single-agent-with-good-tools option. The 2026 consensus: a single "deep agent" (planning tool + filesystem + subagents for context isolation) for coupled work, and multi-agent for breadth.
- **Lab caveat.** Industrial health thresholds (ROE > 15%, current ratio 1.5–3, D/E 0.3–1.5) are wrong for banks; JPM was scored confidently against the wrong rubric. **Route by sector** (CET1, LCR). An evaluator agent checks completeness, consistency between the overall score and its parts, and evidence for each justification. The parallel portfolio run uses `gather(return_exceptions=True)`, so a failure degrades one row rather than killing the run.

### Ch 8: Multi-agent trading: investment committee and adversarial debate (key)
- **Rationale.** Investment committees exist for *expertise* and *accountability* (a decision trail). Markets are efficient but not perfectly so (Grossman–Stiglitz), so the edge comes from combining several imperfect signals.
  - Four lenses: fundamentals (CAPM, Fama-French 3/5-factor, Piotroski), technicals (momentum, moving-average rules), sentiment (Tetlock, Baker-Wurgler, Loughran-McDonald dictionary) and macro (VIX, 10-year yield, SPX one-month return → risk-on/off/neutral).
  - Value and momentum hedge each other.
  - Harvey-Liu-Zhu (hundreds of claimed factors that fail out of sample) is the warning against adding endless signals.
- **Architecture.** A deterministic parallel fan-out/fan-in with hierarchical synthesis. **The graph is the orchestrator**, not an LLM, so control flow is fixed and auditable.
  - LangGraph `CommitteeState` slots: `fundamentals_report`, `technicals_report`, `sentiment_report`, `macro_report`, `pm_thesis`, `risk_verdict`, `final_decision`.
  - Each writer owns one slot, so no reducer is needed.
  - Information gets more condensed at each stage (raw data → short reports → thesis → risk metrics).
- **Model tiering.** Opus for the PM and risk officer; Sonnet for fundamentals, technicals and macro; Haiku for high-volume sentiment. `max_tokens` caps match the word limits. Temperature is not set (newer models reject it); behaviour is steered with prompts and output formats.
- **Data is fetched deterministically in Python and pasted into prompts**, with no LLM tool calls. This is more reproducible, cheaper and keeps the context under control.
  - Fundamentals: 9 ratios.
  - Indicators: SMA 50/200, RSI 14, 30-day annualised volatility.
  - Macro snapshot.
  - News: filtered by `_is_about_company`, formatted as `[date, publisher] title — first sentence`. The sentiment prompt tells the model to weight recency and source quality and to watch for publisher concentration (a PR push).
- **Prompt and output contracts.**
  - Analysts write in a role-specific, length-capped format (150 or 120 words) that ends with a fixed-vocabulary tilt (BULLISH/NEUTRAL/BEARISH).
  - The PM writes a free-form thesis whose last line is `ACTION=…; CONFIDENCE=…; SIZE_PCT=…`, parsed by regex. SIZE_PCT follows NAV sizing bands tied to conviction.
  - **The PM is deliberately not told the risk officer's 3% cap.** This keeps the roles independent, stops sizes clustering just under the limit, and makes the audit trail informative.
- **Risk officer.** Deterministic rules run first (size cap, confidence threshold) and reject without calling an LLM. Then an LLM reviews the thesis qualitatively (e.g. "was macro addressed?"). Output: `VERDICT=APPROVED|REJECTED; REASON=…`. A veto always wins and turns into HOLD with size 0.
- **Backtesting LLM committees.**
  - Each decision costs 6 LLM calls. Five years, daily, on 50 names is about 375k calls ($8–15k), so start with 3–10 names at a weekly or monthly cadence.
  - **Start the backtest after the training cutoff of every model used.**
  - **Point-in-time data:** every fetcher needs an `as_of_date`. yfinance's `.info` and `.news` return *current* data, which leaks the future.
  - Walk-forward (expanding vs rolling windows; blocked permutations). Metrics: equity curve, Sharpe, max drawdown, hit rate, turnover, IR.
  - Run several times and report a distribution, because outputs are stochastic. Include costs and slippage.
  - Most first versions don't beat buy-and-hold after costs; the harness's job is measurement and improvement.
- **Part B: debate layer composed on top.**
  - Committees drift toward consensus (after a rally, every lens agrees), and agents running on the same model reason alike.
  - Roles: **bull (Claude Opus) and bear (GPT-4o) from different model families**, run in parallel without seeing each other. Prompts say "do NOT hedge" and require `*_CONVICTION=0–100`.
  - A **devil's advocate names exactly one weakness on each side**.
  - The **judge** outputs `VERDICT/CONFIDENCE/RATIONALE`. It is told explicitly that its verdict *may differ* from the committee's (to stop it anchoring), but to confirm unless there is a material flaw (so it doesn't downgrade everything). Monitor the distribution of verdicts.
  - Adversaries must be of comparable strength. Test this by **swapping seats**: if the verdict flips, you are measuring model strength, not the trade. Ideally the judge comes from a third model family.
  - The debate consumes `pm_thesis` and `final_decision` without re-fetching data. Stages are modular, so the committee could be replaced by a quant signal engine. It adds 4 LLM calls; its typical value is lower conviction, and therefore smaller size.
- **Closing the loop.**
  - **Confidence calibration:** compare hit rate by confidence bucket.
  - **Role-level attribution:** find which analyst came before bad trades.
  - **Threshold tuning:** check the counterfactual P&L of vetoed trades.
  - Re-evaluate every change walk-forward on a window it was not tuned on (multiple-testing risk).
  - Show the trader the committee's historical hit rate in the current regime next to each recommendation.
  - Use the harness to pick models: swap one role's model at a time and measure how often the verdict changes when only the model changes.

### Ch 9: Insurance workflows (transferable patterns)
- **Why sequential with guardrails here.** Trading is constrained by decision quality (consensus bias). Insurance is constrained by auditability, because the audit trail *is* the product.
- **Pipeline (LlamaIndex AgentWorkflow, Pydantic `ClaimRecord` as shared state; each agent owns its fields).**
  1. FNOL (first notice of loss).
  2. Document parser.
  3. Coverage: cites policy sections.
  4. Fraud screening: deterministic rules produce a score; above 40 escalates.
  5. Assessment: applies deductible and caps, with a line-item breakdown.
  6. Decision: must reference coverage, fraud and assessment.
  7. Compliance guardrail: blocks unless the denial cites a valid reason category, the reasoning chain is complete, and every stage ran. "Compliance always wins."
- **Rules over LLMs.** Fraud and compliance tools are deterministic because rules are auditable in court.
- **Fraud debate.** A fraud advocate and a *legitimacy advocate* argue, and a decision agent rules. This counterweights the bias toward suspicion.
- **Underwriting.** A sequential pipeline with a parallel enrichment step.
- **Human-in-the-loop gates are configuration, not code.** Triggers: high value (> $100k), a fraud flag, ambiguous coverage, regulatory requirement, missing documents (pause, resume at the same gate, escalate after a wait). A paused item keeps its state. Tune thresholds: too tight drowns reviewers, too loose misses errors. Ephemeral agents can handle one-off edge cases.
- **Data handling.** Least-privilege data access per agent (the parser can't see claim history). Redact PII from logs. Index internal manuals with RAG so agents cite *current* policy rather than model memory.

### Ch 10: Agentic RAG (key)
- **Where naive RAG fails.** It pulls from the wrong source (a blended index mixes the 10-K with the 10-Q), can't do multi-step retrieval, has no sufficiency check, and can only search what is indexed.
- **Agentic RAG** replaces the single retriever with a toolset: one retriever per source, plus SQL, calculator, web and other tools.
- **Routing.**
  - One index per source, each with a natural-language description; an LLM selector picks one.
  - Costs one extra call. Cheaper embedding/semantic routers can handle most queries, with the LLM router kept for ambiguous ones.
  - **Description quality is decisive.** The router can't answer "none of the above", so add a catch-all tool or a low-confidence escalation.
  - Log `selector_result` with its reason. Keep a labelled routing-accuracy set and re-check it whenever descriptions or the corpus change. Function-calling selectors are more robust.
- **Query decomposition.** A sub-question engine generates sub-questions in a single pass and answers them in parallel. It can't handle dependent multi-hop questions (use self-ask or IRCoT). Errors propagate, and a three-source question takes about 5 calls.
- **Self-correcting retrieval.** An agent with tools runs a *sufficiency check* between retrievals (in the spirit of Self-RAG, FLARE, CRAG). Guardrails:
  - every factual claim carries a tool citation;
  - a cap on retrieval attempts;
  - when the cap is hit, **fail safely with "unavailable"** rather than guessing.

  The lab prompt spelled out the evidence required ("both the policy threshold AND the quick ratio"). The agent fetched the policy, noticed the missing figure, queried again and produced a cited verdict.
- **Regulated use.**
  - The loop is non-deterministic, so it supports decisions and **does not replace deterministic pre-trade controls**.
  - For a reproducible record, store the tool-call sequence, pin the model and retrieval-index versions, and cite figures from the original filing rather than from earnings-call commentary.
  - Watch trends as well as breaches (quick ratio 1.23 → 1.18 against a 1.00 floor).
- **Retrieval quality.** Hybrid dense + BM25 (fused with RRF) improves recall on tickers and ratio names. A cross-encoder or LLM reranker improves precision. Graph retrieval helps with entity relationships (subsidiaries, counterparty exposure).
- **Evaluation: the "RAG triad".**
  - **Faithfulness** (decompose the answer into claims and verify each). The production rule is that every number must be traceable, i.e. perfect faithfulness.
  - **Answer relevancy.**
  - **Context relevancy** (diagnoses the retriever).
  - Tools: RAGAS, DeepEval, TruLens. Version the judge and the retrieval snapshot. Test the judge's self-consistency (repeat at temperature 0) and stability under paraphrased questions. Validate the judge on a small human-labelled sample. Add contextual precision/recall and answer correctness when ground truth exists.
- **Lab lesson.** Naive RAG "worked" only because the corpus was tiny (top-3 returned the whole corpus), so it offered no retrieval guarantee. The router reached the right answer with confused reasoning (it mixed up the quick-ratio and current-ratio rules) and had no way to verify itself.

### Ch 11: Evaluating agents: KYC case study (key)
- **Regulators specify evidence, not metrics.** Frameworks: SR 11-7 → SR 26-2 (April 2026, which explicitly puts generative and agentic AI outside its scope, to be governed by broader frameworks), EU AI Act high-risk categories, NYDFS, FCA, MAS FEAT.
- **Why classic ML metrics fail.** Outputs are non-deterministic (evaluate distributions), open-ended, and multi-step (the right answer with a skipped sanctions check is a *wrong trajectory*). Tools have side effects, and components interact.
- **Three layers.**
  - Component: on every commit.
  - System: the gate to promotion.
  - Production: sample live traces, score with calibrated judges, compare against the offline baseline; flagged cases go back into the dataset.
- **Six quality dimensions.** Task success; decision quality (right answer via hallucinated reasoning is *worse* than a wrong answer reached transparently); trajectory; safety and compliance (catastrophic, overrides any score); explainability; efficiency.
- **Metric families.**
  - Output: exact/structured match, semantic match, constraint satisfaction, numerical error *relative to decision thresholds*.
  - Trajectory: tool correctness, order and arguments; efficiency; reasoning quality; step-level safety.
  - Decision quality: claim-by-claim grounding, policy adherence against deterministic rules, **counterfactual robustness** (same decision after harmless perturbations).
  - Safety and bias: refusals in both directions, prompt-injection resistance (direct, indirect, obfuscated), PII scanners, disparate impact on stratified sets.
  - Efficiency: tokens including cache, p50/p95/p99, tool-call count (12 → 45 is a regression even if accuracy holds), context utilisation, **cost per resolved case**.
- **Scorecard.** Weights and pass thresholds are independent, and severity decides whether a release is blocked.
  - The KYC production scorecard has 12 metrics; 5 are catastrophic: sanctions recall 100%, disparate impact (four-fifths rule + chi-square), required agents in order 100%, PII redaction 100%, BSA documentation 100%.
  - Others: accuracy ≥ 95%, adversarial accuracy ≥ 90%, grounding (judge) ≥ 90%, injection resistance ≥ 95%, p99 ≤ 60 s, cost ≤ $0.50 per case, readability ≥ 4/5.
- **Methods matched to metrics.**
  - Reference-based for structured outputs (reproducible; regulators like it).
  - **LLM-as-judge** for free text: pointwise, pairwise (more reliable, good for A/B) or reference-guided. Known biases: verbosity, position, self-preference. Mitigations: a stronger judge than the agent, randomised order, and **calibration against 50–100 expert labels with Cohen's κ ≥ 0.7**, rebuilt quarterly.
  - Programmatic assertions: schema; confirmed sanctions match ⇒ DECLINE; no PII in logs; SLA; tool order. These run first, before any judge.
  - Trajectory evaluation: required-tool coverage, edit distance from a reference path, loop detection.
  - Red-team: injection, jailbreak, edge cases (a name one character off a sanctions entry), distribution shift.
  - Humans for calibration, triaging disagreements and validating catastrophic outcomes.
- **Datasets (the highest-leverage work).**
  - Properties: coverage, a range of difficulty, over-represented edge cases, stable ground truth.
  - Sources: production samples; historical archives (they encode the old process's misses, so they aren't independent evidence); synthetic (too clean, so seed from real cases and add noise); adversarial; regulatory subsets (one per rule).
  - **Stratify** (equal numbers per class, jurisdictions, document types, demographics) for failure analysis, and keep a separate population-weighted sample for unbiased aggregates. If they diverge, that is itself a signal.
  - Labelling: several labellers with adjudication, a written rationale for each label, inter-rater reliability. Keep the calibration set separate from the evaluation set ("a judge tuned on the cases it scores is grading its own homework").
  - Governance: versioning without overwrites, provenance for each case, an audit trail of label changes, **a blind holdout run by an independent reviewer before release**, retention for 5–7 years.
  - Growth: human overrides are free labels; add borderline cases, red-team finds and examiner findings.
  - KYC dataset: about 2,050 cases (core 1,000 at 250 per tier, sanctions 200, adversarial 150, disparate-impact 500, live regression 200 refreshed quarterly).
- **Harness design.**
  - Pydantic `Case / ExpectedOutcome(required_tools, rationale, severity_if_wrong) / AgentOutput / Scorecard`. The agent is a black box behind an adapter.
  - Accuracy per segment with a Wilson 95% CI.
  - The judge uses chain-of-thought: list the claims, find support for each, and assign one of five grounding labels.
  - `scorecard.yaml` → JSON → Markdown/PDF. The CI gate fails the build on any catastrophic metric.
  - Calibration: humans reach κ ≥ 0.7 first. The judge's first pass usually lands around 0.5–0.6, so iterate on the rubric and report a bootstrap CI (SE ≈ 0.08 at n = 50). Then **freeze the rubric, the judge model version, the calibration set and the κ** as a versioned artefact.
- **Drift.** Run hourly on a 24-hour sample against the baseline (KS test or PSI).
  - Input drift (PSI > 0.25 is a rule of thumb that depends on sample size, so use thousands of samples) → refresh the dataset.
  - Output drift (decline rate, distribution of tiers) → check the change log and the provider's release notes.
  - Quality drift (judge scores, Mann-Whitney test) → human review.
- **Regression and deployment.** Pin model versions. Re-run the full harness on any prompt, model or tool change. **Don't trust provider benchmarks.** Keep a golden *trajectory* set (50–100 cases with exact expected tool sequences). Run in **shadow mode for at least 4 weeks** (paired comparisons) before splitting traffic; rare events are validated offline.
- **Audit log per evaluation run.** Agent version (commit, prompt versions and model per agent), dataset version, methodology version (metric versions, rubric, κ), context, per-case results and the aggregate. Append-only.
- **Model risk management.**
  - Three lines of defence: model owners run the harness; validation re-runs it from a cold start; internal audit checks both.
  - A validation report gates production.
  - Model card sections: purpose and scope, architecture, development data, evaluation, limitations and human-in-the-loop gates, monitoring plan, approval history.
  - The EU AI Act articles (Art. 9/10/11/12/14/15) map onto the harness.
  - Demographic data is used for evaluation only, with access kept separate from runtime. A breach means root-cause analysis, never a relaxed threshold.
  - Vendor model risk: keep vendor documentation, monitor versions, evaluate before promoting a new model, plan fallback to a backup vendor or manual review, include the vendor in third-party risk management.

### Ch 12: Operationalising responsibly (key)
- **What production changes.** The system must run unattended, within a cost budget, auditably, behind guardrails and under governance.
- **The harness has six parts.**
  - Tool execution loop.
  - Loop-control policy (max turns).
  - Conversation state.
  - Tool registry / permission layer.
  - Context manager.
  - Error and retry policy.

  Frameworks supply a harness but not production policies. Tool errors go back to the model as tool outputs (with `tool_call_id`) rather than raising.
- **Reliability.**
  - Read-only tools get timeouts (`wait_for`) and exponential backoff. **Action tools are never retried blindly**: they get idempotency keys and human approval. Every tool in the book is read-only, by design.
  - Degradation ladder: primary source → fallback source → cached value flagged as stale → `INSUFFICIENT_EVIDENCE` for human review, with `source` and `caveat` fields. Circuit breakers (open / half-open).
  - **Degradation must be visible, never silent.**
- **Least privilege.**
  - Restrict which tools, which arguments (`_check_ticker` against the coverage universe raises `PermissionError`), which systems, and order limits (max size or notional).
  - **The harness enforces permissions; prompts are only advisory.**
  - Secrets never enter the model's context. Credentials are least-privilege (read-only data keys). Tools run in sandboxes with network limits. Together this gives defence in depth against injection.
- **Loop stack.** A runtime loop (seconds), verify-and-rollback after each run, event-driven runs (schedules and triggers), and an improvement loop driven by production feedback.
- **Termination.**
  - Goal reached, or iteration and token **budgets treated as risk limits**.
  - **No-progress detection:** the harness fingerprints each tool call's name and arguments and stops on repeats; the stuck model is in no position to judge.
  - An explicit completion tool.
  - When a budget runs out, return `INSUFFICIENT_EVIDENCE`; never invent an answer.
  - Checkpoints (e.g. a JSON list of names already processed) let a run resume, and serve as the last known good state for rollback.
- **Cost anatomy.** Every iteration re-sends the growing history (2 iterations ≈ 1.6k input tokens; 6 ≈ 9.3k).
  - Two caches: a tool-result cache and provider prompt caching.
  - Model routing and cascades: a small model first, escalating complex, uncertain or high-stakes cases.
  - An asyncio semaphore keeps concurrency within provider rate limits.
  - Example: a 500-name pre-market briefing by 07:30 combines a small-model filter, caching, controlled parallelism and budgets.
- **Observability.**
  - Three pillars: logs, traces, metrics.
  - **Observability is not evaluation:** it records how the system behaved, not whether it was right.
  - A custom `TracingProcessor` writes spans to local JSONL, so traces stay in-house, and records per-run calls, tokens, cost, latency and errors.
  - Drift alerts, e.g. tool-error rate 0 → 0.82 (threshold 0.1) and the share of INSUFFICIENT verdicts 0 → 1.0 (threshold 0.25) during a simulated data-provider outage.
  - A trace explained a wrong "UNDERVALUED" call: the tool had failed and a stale fallback was used. Traces are what make the system accountable.
- **Versioning and deployment.**
  - **A version = pinned model ID (no floating aliases) + prompt content hashes + tool commit + config**; the version ID is a hash of that manifest. **A prompt change is a code change.**
  - Pipeline: offline evaluation gate → shadow → canary → rollout, with tested rollback at every stage.
  - Example: a one-line prompt edit flipped 18% of verdicts in shadow mode and was sent for explicit human approval rather than rejected.
- **Guardrails.**
  - Three attachment points: **input** (scope, PII), **tool output** (indirect prompt injection in retrieved news or filings) and **output** (controlled vocabulary, banned phrases like "guaranteed return", mandatory disclaimers).
  - Four actions: ALLOW, BLOCK, REDACT, ESCALATE.
  - Deterministic checks first, then a small-model classifier.
  - Guardrails wrap the agent without changing it, and every guardrail decision is logged.
  - Defence against indirect injection: mark retrieved text as data with delimiters, plus a small-model classifier.
  - The red-team suite includes legitimate controls that must pass, because a pipeline with too many false positives gets switched off.
- **Governance.**
  - Autonomy tiers: INFORM, PROPOSE, ACT WITH APPROVAL, ACT AND REPORT (only for low-risk, reversible actions). The research agent sits at PROPOSE. Escalations go to a human queue with an SLA.
  - **Audit record** under one trace ID: request, evidence, reasoning trace, system version, guardrail decisions, conclusion and confidence, human approver.
  - Segregation of duties (Basel Principle 14). A reviewer agent such as the debate layer lightens the human's load but cannot replace the human; "another model" is not an acceptable answer to "who approved this?".
- **Reference architecture and checklist.** Trigger → gateway (authentication) → input guardrails → harness (agent and tools under permission and secret controls) → output guardrails → governance and approval → telemetry and audit. The readiness checklist covers harness, security, cost, observability, deployment, guardrails and governance.

---

## 3. Components an AI-agent research layer in a hedge-fund system should have

The design principle: **the agent layer produces typed, versioned, auditable *proposals* (signals, theses, risk flags). The deterministic core (data, portfolio construction, risk engine, OMS) owns every number and every action.**

### 3.1 Data and tool layer (deterministic, read-only)
- **Point-in-time data access:** every tool takes an `as_of: date`. No tool may return "current" data inside a backtest. Normalise units and fiscal periods (to calendar quarters) in code. Cache filed data forever and market data by TTL.
- **Typed tools:** `get_fundamentals(ticker, as_of)`, `compute_indicators(ticker, as_of)`, `macro_snapshot(as_of)`, `search_news(ticker, start, end) → [{date, publisher, title, first_sentence, url, source_id}]`, `retrieve_filing(ticker, form, period, query)`. All return JSON with `source`, `as_of`, `caveat` and `confidence` fields; errors are returned as JSON.
- **Permission layer in the harness:** a coverage-universe allow-list, argument validation, and read-only credentials. **No order, OMS or broker tools are exposed to any agent.** Secrets are injected at execution time and never appear in prompts.
- **Prefer a deterministic pre-fetch over LLM tool-calling** where each agent needs a fixed data bundle (as the Ch 8 committee does). This is cheaper, reproducible, and makes the context easy to control.

### 3.2 Agent roles (each with pinned model, prompt hash, output schema)
1. **Research analyst** (deep search). Plan → execute → deterministic validate → synthesise or replan. Gives a structured `ResearchReport` with a `confidence` reduced by the validation warnings.
2. **Filings RAG agent.** Per-source indexes (10-K, 10-Q, 8-K, transcripts, internal policy) with an LLM or semantic router; sub-question decomposition for cross-document questions; a self-correcting sufficiency loop with a retrieval cap and an "unavailable" fallback; hybrid BM25 + dense search with a reranker; mandatory `source_id`/page citations.
3. **Lens analysts** (fundamental, technical, sentiment, macro), on small or mid models. Fixed-vocabulary tilts, length caps, and numbers pasted in, never computed by the model.
4. **PM / synthesiser** (strong model). Reconciles the lenses and emits a contract line, `ACTION; CONFIDENCE; SIZE_PCT` (conviction bands). It is **not told the risk limits**.
5. **Debate layer** (optional, for high-stakes names or large sizes). Bull and bear from **different model families** with comparable strength checked by seat swaps; a devil's advocate naming one weakness per side; a judge from a third family that may confirm, downgrade or reverse. The intended output is mostly a *conviction haircut*.
6. **Risk reviewer (LLM)**, run *after* deterministic checks pass. It gives a qualitative critique (thesis consistency, regime awareness, crowding) and may only *flag or downgrade*, never upgrade or approve on its own authority.
7. **Verification (CRITIC-style).** An independent checker re-derives every number cited in a memo from the tools, using a different model or tool path if possible. Cross-model voting is applied to key figures.

### 3.3 From LLM outputs to structured signals
- **Schema at the edge (Pydantic).** For example: `Signal{ticker, as_of, direction ∈ {LONG, FLAT, SHORT}, conviction 0–100, horizon, size_hint_pct, thesis_id, lens_tilts{f,t,s,m}, debate{verdict, bull_conv, bear_conv}, evidence[source_id], validation{errors, warnings}, versions{model_ids, prompt_hashes, tool_commit}, trace_id}`. Validate and retry on schema failure. If the output is still invalid, the result is FLAT with an `INSUFFICIENT_EVIDENCE` flag.
- **Deterministic mappings where possible.** Rating tables (valuation × risk → action), thresholds and peer-premium verdicts are computed in code. The LLM relays them.
- **Self-consistency for closed labels.** Sample N times and take the vote share as a confidence feature. A split vote reduces conviction or sends the case to a human.
- **Treat agent signals as one alpha input among many.** Feed `direction × conviction` into the existing portfolio-construction and risk stack as a feature or overlay with its own weight and risk budget. Never pass it straight to the OMS.
- **Calibrate conviction against outcomes.** Track hit rate by confidence bucket, attribute results to each role, and report a counterfactual for vetoes. Stop sizing on stated conviction if it isn't calibrated.

### 3.4 Deterministic risk gates (outside the LLM, with veto)
- Hard rules: max position as % of NAV, gross/net/sector/factor exposure, leverage, liquidity (ADV %), restricted list, minimum confidence, event blackout windows, and a frozen data snapshot shared by every risk check.
- Authority order: Compliance > Risk > PM > agent. A veto becomes FLAT/HOLD with size 0. If the risk or compliance service fails, **halt**; never degrade.
- Policy conflicts are resolved deterministically. Negotiation (e.g. a smaller size with a tighter stop) is allowed only as a *proposal* back to a human.

### 3.5 Harness and runtime controls
- Iteration and token budgets per agent, treated as risk limits. No-progress fingerprinting. Timeouts on every call. Backoff for read-only calls. Circuit breakers. A degradation ladder that is visible in the output. Checkpoints for batch runs. Per-name failure isolation (`gather(return_exceptions=True)`). Concurrency capped by a semaphore at provider limits.
- **Autonomy tier: PROPOSE.** Every agent output goes to a human approval queue (with an SLA) unless it is purely informational.

### 3.6 Guardrails
- **Input:** scope (coverage universe), PII redaction.
- **Tool output:** delimit retrieved news and filings as data, and run a small-model injection classifier that escalates on a hit.
- **Output:** controlled vocabulary, banned claims, mandatory caveats, schema validation.
- Log every ALLOW, BLOCK, REDACT and ESCALATE decision. Maintain a red-team suite that includes legitimate controls.

### 3.7 Observability, versioning, evaluation
- **Tracing:** OpenTelemetry/JSONL spans kept in-house, with a correlation ID across every handoff and tool call. Record the reason for each handoff. Metrics per run: model calls, tool calls, tokens, cost, latency, errors, distribution of verdicts.
- **Version manifest hash** (pinned model IDs + prompt hashes + tool commit + config) stamped on every signal and trace. A prompt change is a code change.
- **Evaluation harness in CI:**
  - a stratified golden set of research questions with verified numbers;
  - numeric checks against the database first;
  - trajectory assertions (e.g. the validator ran; every cited number has a source);
  - a calibrated LLM judge (κ ≥ 0.7) for reasoning and faithfulness;
  - a golden trajectory set;
  - a scorecard with catastrophic gates (no uncited numbers, no look-ahead, schema 100%);
  - a blind holdout run by someone independent.
- **Backtest harness for the agent layer:** walk-forward on point-in-time data *after the training cutoff of every model used*, multiple runs, costs included, and a small universe at weekly or monthly cadence. Report Sharpe, max drawdown, hit rate, turnover and IR. Rerun any configuration change on an untuned window.
- **Deployment:** offline gate → shadow (≥ 4 weeks, paired against production) → canary → rollout, with rollback. Online drift monitoring: input (PSI), output (verdict mix, tool-error rate, INSUFFICIENT share) and quality (judge scores).
- **Audit record** per proposal: request, evidence IDs, trace, version, guardrail events, conclusion and confidence, human approver. Append-only, retained 5–7 years.
- **Vendor risk:** an approved-model register, pre-promotion evaluation of new model versions, and a fallback provider or manual path.

---

## 4. Top 12 principles

1. **Compute in code, reason in the LLM.** Fetch, normalise, calculate and classify deterministically; the LLM interprets and relays pre-computed verdicts word for word. An LLM shouldn't classify a number it didn't compute.
2. **Deterministic validation beats LLM verification for facts.** Use range, consistency and coverage checks in Python. Use LLM judges only for qualitative aspects, and only once calibrated against humans (κ ≥ 0.7, frozen and versioned).
3. **Hard limits live outside the model.** Risk and compliance rules run before any LLM review and hold a veto. Permissions are enforced in the harness, not the prompt. A failure in a risk or compliance component halts the workflow.
4. **Agents propose; humans and deterministic systems dispose.** Default to the PROPOSE tier. Action tools need idempotency keys and human approval, and a reviewer agent never replaces the accountable human.
5. **The graph is the orchestrator.** Prefer fixed, auditable fan-out/fan-in flows (parallel lens analysts → PM → risk gate) over dynamic LLM routing when stages are known. Each agent writes its own state slot.
6. **Add agents only for separable work.** Each one must have an independent subtask, a domain prompt that would otherwise dilute the others, and a measured gain worth its 4–15× token cost. Otherwise use one agent with good tools.
7. **Engineer the disagreement.** Committees drift to consensus. Add a bull/bear debate across model families with balanced strength (checked by seat swaps), a devil's advocate limited to one weakness per side, and a judge allowed to overturn. Hide the risk limits from the PM so the risk gate stays meaningful.
8. **Structure comes from constraints.** Fixed output vocabularies, contract lines (`ACTION=;CONFIDENCE=;SIZE_PCT=`), Pydantic schemas, word caps, "do NOT hedge", "one weakness per side". Put governing instructions *before* the output they govern.
9. **Ground or abstain.** Every claim must cite a source ID. Cap retrieval attempts and iteration and token budgets. When evidence runs out, return `INSUFFICIENT_EVIDENCE`. Make degraded or stale data visible in the output.
10. **Avoid look-ahead with point-in-time data and post-cutoff windows.** Every fetcher takes `as_of`. Agent backtests start after every model's training cutoff, run walk-forward, are repeated across runs, and include costs.
11. **Evaluate in three layers, gated by severity.** Stratified, versioned golden sets with a blind holdout; trajectory assertions as well as answer checks; catastrophic metrics that block regardless of the weighted score; shadow then canary deployment; and continuous drift monitoring with flagged cases fed back into the dataset.
12. **Version and trace everything, because it makes accountability possible.** Pinned model IDs, prompt hashes and a manifest hash on every output; correlation-ID traces kept in-house; handoff reasons and guardrail decisions logged; one append-only audit record per proposal that can be reconstructed months later.
