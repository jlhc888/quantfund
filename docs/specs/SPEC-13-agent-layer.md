# SPEC-13 — Agent layer (LLM research signals)

> **Status:** implemented in Phase 6 (`agents/`: schema, llm, snapshot, cache, runner, grounding, gate, memory,
> mandate, tools, strategy; `data/evidence.py`; `core/model_registry.py`; `portfolio/overlays.apply_risk_flags`).
> **Exit criterion met, enforced in code:** an agent strategy cannot be locked, holdout-tested, approved or promoted
> on any window that starts on or before its model's training cutoff (`configs/agents/models.yaml`; unknown model =
> contaminated). On all synthetic history every agent score is rejected `CONTAMINATED_BEFORE_CUTOFF`.
> **Amendments made during implementation:**
> - **The gate lives in `agents/gate.py`** (re-exported by `signals.agent_gate`), so the agent layer imports only
>   `core` + L1-L2; a static test enforces this and that nothing in L4-L7 or `research` imports `agents`.
> - **Model registry is in `core`** so research (lock, holdout) and governance (approval, promotion) enforce the
>   same rule without importing the agent layer. Strategy names: `agent:{id}@{prompt_version}[+mem]:{model}`.
> - **The model that actually answered is recorded** (`served_model`): with refusal fallbacks it can differ from the
>   model requested, and the contamination rule applies to the one that answered.
> - **AC-13.3.1** holds with dispersion shrinkage off (the default); shrinkage is optional because it changes the
>   {+0.8, FLAT} → 0.4 identity by design.
> - **Memory** returns predictions resolved STRICTLY before the decision time; a prediction whose outcome bar is the
>   decision bar is not yet context.
> - **Development contamination studies** run with `enforce_cutoff=False` (and `masked=True` for entity masking);
>   such scores can never reach the ledger as evidence because the lock/holdout/approval checks still apply.
> - **Optional SDKs are not installed:** the Anthropic adapter (`uv add anthropic`) and the MCP server
>   (`uv add mcp`) are written against the documented APIs but untested against live services; everything else
>   runs offline with `MockLLM`.
> - **`claude-opus-5-5` cutoff** is registered conservatively as 2026-06-30; verify against the model card.

**Extends SPEC-04 §04.6 (agent gate). New package `quantfund/agents/` at L3: may import L1–L2 only; nothing at L4–L7 imports it.**
**Sources:**
- **ai-hedge-fund v2:** content-hashed PIT snapshots, the LLM cache as an audit record, abstain on failure, blend and clamp.
- **daily_stock_analysis:** downgrade-only risk agent, transition validator.
- **TradingAgents:** news-window PIT filter. Also two counter-examples: future-leaking memory and non-PIT fundamentals.
- **Vibe-Trading:** mandate gate (DENY vs PAUSE), HALT file, training-cutoff warnings.
- **AI-Trader:** falsifiable prediction records.
- **multi-agent-hedgefund:** typed review triggers.
- **Anthropic financial-services:** tiered isolation; the untrusted-document reader has no tools.
- **OpenBB / Equibles:** MCP tool discovery and allowlists. Neither enforces `as_of`.

## First principles
1. **An agent is a signal generator with huge degrees of freedom** (prompt wording, model, persona, temperature, memory). Each variant is a trial. Without trial counting, prompt iteration is p-hacking.
2. **Two specific failure modes.**
   - *Contamination:* the model remembers what happened after `as_of`. Only data after every model's training cutoff can evaluate it.
   - *Confabulation:* cited facts and numbers may not exist.
3. **Bound the harm structurally.** Agent output can only be a **score** (C2) or a **downgrade**. It is never a weight, a size or an order. A hallucination can then cost opportunity, never add risk.
4. **Determinism and cost.**
   - The same point-in-time snapshot must give the same prompt and the same cached answer. That makes backtests replayable.
   - The model is called only when the information set changes: about 4 calls per name per year, against about 20 calls per name per day for agent loops. Only that rate makes cross-sectional breadth affordable.

## 13.1 Evidence store (`data/evidence.py`)
```python
class EvidenceItem(BaseModel):
    evidence_id: str              # sha256(source, uri, content)[:24]
    source: str; uri: str | None; kind: Literal["filing","news","transcript","price_snapshot","other"]
    published_at: datetime | None # UTC-aware
    available_at: datetime        # >= published_at + ingest_lag (configurable, recorded in config hash)
    content_sha256: str
class EvidenceStore(Protocol):
    def get(self, ids: list[str]) -> dict[str, EvidenceItem]
```
New `gate()` rejections:
- `UNRESOLVED_EVIDENCE`: the ID is unknown.
- `EVIDENCE_AFTER_DECISION`: `available_at > decision_time`.
- `UNDATED_EVIDENCE_IN_BACKTEST`: no date, in backtest mode.
* **AC-13.1.1** A citation with `available_at = decision_time + 1µs` is rejected.
* **AC-13.1.2** Undated evidence is rejected in backtest mode and accepted in live mode.
* **AC-13.1.3** Timezone-offset timestamps compare correctly.

## 13.2 Snapshot → prompt → cached record (`agents/snapshot.py`, `agents/runner.py`)
```python
class Snapshot(Protocol):
    kind: str; as_of: date
    def content_hash(self) -> str        # over content + data-store version id; excludes as_of
    def render(self) -> str              # date-free text; numbers pre-computed in Python
    def evidence_ids(self) -> list[str]
class PromptRecord(BaseModel):
    key: str                             # sha256(agent_id, model_id, prompt_version, system, user)
    agent_id: str; model_id: str; prompt_version: str; snapshot_hash: str
    system: str; user: str; response: str; parsed: dict | None; parse_error: str | None
    usage: dict                          # tokens, $ cost, latency_ms
    created_at: datetime
def run_agent(agent: AgentSpec, snapshot: Snapshot, llm: LLMClient, cache: PromptCache) -> AgentSignal | Abstain
```
- Output is a typed schema (pydantic) with constrained decoding. An invalid output gets one retry, then becomes `Abstain(PARSE_ERROR)`.
- The cache is the source of truth for backtests, so model non-determinism doesn't make replays drift.
* **AC-13.2.1** Two `as_of` dates with an identical snapshot produce one LLM call (mock counter).
* **AC-13.2.2** A change to the system prompt produces a new cache key.
* **AC-13.2.3** A parse failure stores the raw response.

## 13.3 ABSTAIN ≠ FLAT
```python
class Abstain(BaseModel):
    symbol: str; as_of: date; agent_id: str
    reason: Literal["LLM_ERROR","PARSE_ERROR","INSUFFICIENT_DATA","TIMEOUT"]
```
- `gate()` returns `(scores, rejections, abstentions)`. FLAT maps to 0.0; Abstain maps to NaN.
- Blending uses a NaN-aware mean, with a minimum-coverage rule: score a name only if at least k agents voted on it.
- Dispersion shrinkage replaces debate: `score_blend = mean·(1 − dispersion/dispersion_max)`.
* **AC-13.3.1** Blending {+0.8, abstain} gives 0.8; blending {+0.8, FLAT} gives 0.4.
* **AC-13.3.2** An abstention rate above 30% per agent per day raises a preflight warning.

## 13.4 PIT-bounded memory & prediction ledger (`agents/memory.py`)
```python
class AgentPrediction(BaseModel):
    signal: AgentSignal; decision_time: datetime; horizon_end: date
    resolved_at: datetime | None          # available_at of the horizon_end bar (next-open convention)
    realized_ret: float | None; benchmark_ret: float | None; outcome: Literal["hit","miss","neutral"] | None
def past_context(agent_id, symbol, as_of: datetime, n: int) -> list[AgentPrediction]   # resolved_at <= as_of ONLY
```
Memory is **off by default**. Turning it on makes a separate agent version, counted as a separate trial, because memory changes the prompt every day and destroys the cache hit rate.
* **AC-13.4.1** Property test over random replay dates: the context at date d never contains a prediction whose `horizon_end ≥ d`.

## 13.5 Agents are strategies
- `register_agent_strategy(agent_id, model_id, prompt_version, snapshot_kind)` creates the strategy `"agent:{agent_id}@{prompt_version}:{model_id}"`. Its output is a C2 Scores frame.
- Each variant is one ledger trial in family `agent:{agent_id}`, so it counts toward DSR and effective K (SPEC-11).
- **Model registry:** `model_id → training_cutoff`. An unknown cutoff counts as contaminated.
- **Promotion** uses the same gates as `ml_ridge` (G1–G4, plus G2b if relevant), with the evaluation window restricted to dates after the cutoff. This is enforced, not documented.
- **Contamination measurement (development only).** Each pre-cutoff test is run in parallel on entity-masked prompts (ticker and name replaced) and date-free prompts. The masked-vs-unmasked IC gap estimates memorisation. These runs are never evidence for promotion.
* **AC-13.5.1** The promotion gate refuses any agent whose evaluation window contains a date ≤ cutoff.
* **AC-13.5.2** The ledger trial count increments per prompt version.
* **AC-13.5.3** Every agent report shows its IC against the random-control baseline (SPEC-11 §11.2).

## 13.6 Downgrade-only risk-flag channel (`portfolio/overlays.py`)
```python
class RiskFlag(BaseModel):
    symbol: str; as_of: date; action: Literal["VETO_NEW_LONG","VETO_NEW_SHORT","CAP","EXIT"]
    cap_abs_weight: float | None; evidence: list[str]; agent_id: str; trace_id: str
def apply_risk_flags(w: pd.Series, w_prev: pd.Series, flags: list[RiskFlag]) -> tuple[pd.Series, list[ClampEvent]]
```
Invariants:
- `|w_out[i]| ≤ |w_in[i]|`.
- `sign(w_out[i]) ∈ {sign(w_in[i]), 0}`.
- Freed weight goes to **cash** and is never redistributed.
- Every flag passes the §13.1 evidence gate.
- Monitored metrics: the veto rate, and the counterfactual P&L of vetoed names.

* **AC-13.6.1** Property test: no flag ever increases |w| or flips its sign.
* **AC-13.6.2** A flag without evidence is rejected.

## 13.7 Numeric grounding
Every number in an agent's thesis must be grounded:
- **Declared numbers** (schema field `claims: list[{metric, value}]`) must match the snapshot within tolerance (relative 1%, or an absolute floor).
- **Undeclared numbers** (regex over the thesis text) count as WARN.
- A mismatch rejects the signal with reason `UNGROUNDED_NUMBER`.
* **AC-13.7.1** A thesis claiming revenue growth of 25% when the snapshot says 12% is rejected.

## 13.8 Agent mandate & human review
```python
class AgentMandate(BaseModel):
    universe: set[str]; max_sleeve_gross: float; max_name_weight: float; allowed_actions: set[str]
    expires_at: datetime; approved_by: str
```
- **Structural breaches → DENY:** a name outside the universe, a disallowed action, an expired mandate.
- **Quantitative breaches → PAUSE for review:** sleeve gross over its cap, or a name weight over its cap.
- **Review triggers:** low confidence, conflict between agents, a large weight change, a data-quality flag, and every new short.
- Review goes into a human queue with an SLA. The agent layer's autonomy tier is **PROPOSE**.

## 13.9 Cost & usage accounting
Per run: calls, tokens, dollars and cache hit rate, per agent. A **daily budget** is enforced: once it is exhausted, every further item becomes `Abstain(LLM_ERROR)`. Nothing degrades silently. Totals are stamped on the run card and the ledger.

## 13.10 Read-only, PIT-enforcing tool server (MCP, optional extra `mcp`)
- Built with the official `mcp` SDK.
- Tools wrap `Panel.as_of`, `FactTable.as_of`, `EvidenceStore.get` and research reports. Every tool **requires** `as_of`, and the server enforces it: no row with `available_at > as_of` is ever returned.
- There are no write tools and no execution tools. Tools are allowlisted.
- **Tiered isolation:** the agent that reads untrusted documents (filings, news) has **no tools**. A separate critic re-verifies its claims through the tool server.
* **AC-13.10.1** Asking any tool for data after `as_of` returns nothing from the future (property test).
* **AC-13.10.2** No tool can modify state (static check of the registered tool list).

## 13.11 What agents never do
Agents never:
- set sizes or quantities;
- submit, modify or cancel orders;
- override a risk limit;
- add exposure through a risk flag;
- see risk limits in their prompts (otherwise the gate stops being an independent check);
- run in the production path as a bull/bear debate.
