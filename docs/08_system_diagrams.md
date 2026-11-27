# 08 — System diagrams

One diagram per layer, each naming the modules that implement it, followed by the end-to-end flows that cross
layers. The diagrams are written by hand. The import graph, module reference and traceability matrix are
**generated from the code** by `uv run quantfund docs`, and a test fails if they are stale:

| generated file | what it holds |
|---|---|
| [reference/codebase.md](reference/codebase.md) | every module by layer: purpose, specs, public API, imports, users, stores, tests |
| [reference/dependencies.md](reference/dependencies.md) | layer-to-layer import graph and every exception to the dependency rule |
| [reference/traceability.md](reference/traceability.md) | spec → acceptance criterion → test, with the untested criteria listed |
| [reference/data_schema.md](reference/data_schema.md) | every dataset and state file: columns, types, keys, event and knowledge time, producers, consumers, and how datasets join |
| [knowledge_graph.json](knowledge_graph.json) / [knowledge_graph.html](knowledge_graph.html) | one graph tying layers, modules, specs, ACs, tests, CLI commands, stores and docs (open the HTML in a browser) |

Arrow conventions: solid arrows are data flow, dotted arrows are gates and controls, cylinders are persistent
stores. `C1`–`C5` are the data contracts of [02_architecture.md](02_architecture.md) §2.3.

**Contents:**
- [Layer map](#0-layer-map)
- [Data](#1-data-layer-l1)
- [Features & labels](#2-features--labels-l2)
- [Alpha & ML](#3-alpha-signals-and-ml-models-l3)
- [Agents](#4-agent-layer-l3)
- [Portfolio](#5-portfolio-construction-l4)
- [Risk](#6-risk-l5)
- [Backtest](#7-backtest-engine)
- [Research](#8-research-integrity)
- [Execution & live](#9-execution-and-the-daily-run-l6l7)
- [Governance](#10-governance-and-promotion)
- [Options](#11-options)
- [Operator surface](#12-operator-surface)
- [Smart money](#13-smart-money-disclosure-signals-spec-17)

---

## 0. Layer map
```mermaid
flowchart TB
    subgraph CC["Cross-cutting"]
        RES["Research integrity<br/>research/"]
        BT["Backtest<br/>backtest/"]
        OPT["Options<br/>options/"]
    end
    OPS["Operator surface<br/>cli · dashboard/ · live/brief"]
    L7["L7 Live operations<br/>live/ · monitoring/"]
    L6["L6 Execution<br/>execution/"]
    L5["L5 Risk<br/>risk/ · costs/"]
    L4["L4 Portfolio construction<br/>portfolio/"]
    L3["L3 Alpha & ML & Agents<br/>signals/ · models/ · agents/"]
    L2["L2 Features & labels<br/>features/ · labels/"]
    L1["L1 Data (point-in-time)<br/>data/"]
    CORE["Core<br/>config · calendar · hashing · persist · model_registry"]
    PIPE["Composition root<br/>pipeline.py"]

    L1 --> L2 --> L3 -->|"C2 scores"| L4 -->|"C3 target weights"| BT
    L4 -->|"C3 target weights"| L7 --> L6
    L5 -.->|"limits · covariance · rules"| L4
    L5 -.-> L6
    L1 --> OPT
    BT --> RES
    RES -.->|"lock · holdout"| L7
    PIPE --- L3
    PIPE --- L4
    PIPE --- BT
    OPS --> L7
    OPS --> RES
    CORE --- L1
```
The dependency rule (lower layers never import higher ones) and its seven accepted exceptions are listed in
[reference/dependencies.md](reference/dependencies.md).

## 1. Data layer (L1)
```mermaid
flowchart LR
    subgraph SRC["Sources"]
        SYN["synthetic.py<br/>regime-switching market<br/>+ planted signal"]
        SYNF["synthetic_facts.py<br/>planted filings"]
        CSV["adapters: csv · yfinance"]
        CSVU["adapters: csv_universe<br/>delisting-aware"]
        SEC["adapters/sec.py<br/>EDGAR client"]
        FIGI["adapters/openfigi.py<br/>CUSIP → FIGI"]
        HOUSE["congress.py<br/>House Clerk PTRs"]
        FMPP["providers/fmp.py<br/>prices · delisted · statements<br/>insiders · Congress"]
        EQP["providers/equibles.py<br/>prices · facts · insiders (10b5-1)<br/>Congress · short interest · FTD · 13D/G"]
    end
    SCH["data/schema.py<br/>every dataset's columns, key,<br/>event + knowledge time"]
    BASE["adapters/base.py<br/>transform_query → extract → transform<br/>raw archive · partial-bar guard"]
    VAL["validate.py<br/>fail-closed checks<br/>cross-source · canaries"]
    STORE[("store.py<br/>versioned Parquet + DuckDB<br/>+ raw bytes")]
    PANEL["panel.py<br/>C1 Panel · as_of · between"]
    SM["secmaster.py / secmaster_build.py<br/>ticker · exch_ticker · cik · cusip<br/>validity intervals"]
    REF["reference.py<br/>C1b PIT sectors, shares out"]
    FACTS["facts.py<br/>C5 bitemporal FactTable"]
    FUND["fundamentals.py · insiders.py<br/>holdings13f.py · edgar_ingest.py"]
    EVID["evidence.py<br/>agent evidence store"]
    UNI["universe.py<br/>liquid_universe · pit_universe"]

    SYN --> PANEL
    CSV --> BASE
    CSVU --> BASE
    BASE --> VAL --> STORE --> PANEL
    SEC --> FUND --> FACTS --> STORE
    FIGI --> SM
    HOUSE --> STORE
    FMPP --> BASE
    EQP --> BASE
    FMPP --> FACTS
    EQP --> FACTS
    SCH -.->|"validate before write"| STORE
    SYNF --> FACTS
    SM --> PANEL
    REF --> PANEL
    FACTS -->|"panel.facts"| PANEL
    PANEL --> UNI
    SM -.-> UNI
    EVID -.->|"available_at ≤ decision"| PANEL
```
Rule: every row carries `available_at`, and every view (`Panel.as_of`, `FactTable.as_of`, delistings) shows only
what was knowable at that time. Provider responses are rebuilt to the same contracts (raw prices from
split-adjusted bars, knowledge time from acceptance or filing date) and validated against the schema registry; the
full schema of every dataset is the generated [reference/data_schema.md](reference/data_schema.md). Specs: SPEC-01,
SPEC-09, SPEC-17 §17.1, SPEC-18.

## 2. Features & labels (L2)
```mermaid
flowchart LR
    PANEL["C1 Panel"] --> T["transforms.py<br/>cs_rank · zscore · winsorize"]
    PANEL --> V["volatility.py<br/>range estimators"]
    PANEL --> M["momentum.py<br/>12-1, reversal"]
    PANEL --> R["regimes.py · relative.py<br/>Bernut regimes, relative series"]
    PANEL --> FD["fracdiff.py"]
    PANEL --> F["fundamental.py<br/>GP/A · insider · ownership"]
    PANEL --> CG["congress.py<br/>net members buying"]
    PANEL --> OF["options.py<br/>HAR-ridge RV forecast · VRP"]
    PANEL --> L["labels/<br/>forward returns · triple barrier<br/>uniqueness weights"]
    LINT["devtools/leaklint.py<br/>static look-ahead checks"] -.->|"QL001…QL005"| T
    T & V & M & R & FD & F & CG & OF --> FEAT["features (causal)"]
```
Rule (FEAT-CAUSAL): a feature at date t uses only data available at t's close, and labels start after the decision
bar. Specs: SPEC-02, SPEC-11 §11.1/§11.3, SPEC-14 §14.4.

## 3. Alpha (signals) and ML models (L3)
```mermaid
flowchart LR
    FEAT["features"] --> REG["signals/strategies.py<br/>registry of pure score functions"]
    REG --> P1["price: momentum_12_1 · short_reversal<br/>low_vol · regime_relative · composite"]
    REG --> P2["PIT: gross_profitability · insider_net_buy<br/>ownership_breadth · congress_net_buy"]
    REG --> P3["ML: ml_ridge · ml_gbm"]
    REG --> P4["agent:{id}@{prompt}:{model}"]
    P3 --> MP["models/pipeline.py<br/>walk-forward OOS predictions"]
    MP --> PRE["models/preprocessing.py<br/>split-aware scaling"]
    MP --> LIN["models/linear.py · gbm.py"]
    MP -.->|"purged folds"| CV["research/cv.py"]
    ER["models/expected_returns.py<br/>scores → μ for optimisers"]
    P1 & P2 & P3 & P4 --> C2["C2 Scores<br/>date × symbol"]
    C2 --> ER
```
Rule: a strategy is a pure function `(panel, params) → scores`; the backtest and the live runner call the same
function. Specs: SPEC-04, SPEC-09 §09.6–§09.8, SPEC-17.

## 4. Agent layer (L3)
```mermaid
flowchart LR
    EVID["data/evidence.py<br/>evidence items"] --> SNAP["agents/snapshot.py<br/>content-hashed PIT snapshot"]
    PANEL["C1 Panel · C5 facts"] --> SNAP
    MEM["agents/memory.py<br/>resolved predictions only"] -.-> SNAP
    SNAP --> RUN["agents/runner.py<br/>prompt → cached call"]
    CACHE[("agents/cache.py<br/>audit record")] <--> RUN
    LLM["agents/llm.py<br/>MockLLM · Anthropic adapter"] <--> RUN
    TOOLS["agents/tools.py<br/>read-only PIT tools · MCP"] -.-> LLM
    RUN --> SIG["agents/schema.py<br/>AgentSignal · Abstain"]
    SIG --> GROUND["agents/grounding.py<br/>numbers match snapshot"]
    GROUND --> GATE["agents/gate.py<br/>evidence · cutoff · mandate"]
    MAND["agents/mandate.py<br/>DENY · PAUSE"] -.-> GATE
    REGM["core/model_registry.py<br/>training cutoffs"] -.->|"contamination"| GATE
    GATE -->|"C2 scores"| STRAT["agents/strategy.py → signals registry"]
    GATE -->|"downgrade only"| FLAGS["portfolio/overlays.py<br/>apply_risk_flags"]
```
Rule: agents propose and deterministic code disposes. Agent output is a score or a downgrade, never a weight or an
order. Spec: SPEC-13.

## 5. Portfolio construction (L4)
```mermaid
flowchart LR
    C2["C2 Scores"] --> CONS["portfolio/construction.py<br/>scores_to_weights"]
    COV["risk/covariance.py<br/>sample · Ledoit-Wolf · factor"] --> CONS
    CONS --> ALLOC["allocators.py<br/>EW · inverse-vol · ERC · HRP · MVO"]
    CONS --> OPTIM["optim.py<br/>CVaR / CDaR LP · risk budgets<br/>in-solver constraints"]
    CONS --> HIER["hierarchical.py<br/>NCO · HERC · MP denoise"]
    ER["models/expected_returns.py · Black-Litterman"] --> OPTIM
    ALLOC & OPTIM & HIER --> CON["constraints.py<br/>max weight · gross · net"]
    CON --> HYG["hygiene.py<br/>no-trade band · hysteresis"]
    HYG --> OVL["overlays.py<br/>risk appetite · vol target<br/>drawdown ladder · risk flags"]
    SLV["sleeves.py · sizing.py<br/>bootstrap Kelly"] -.-> OVL
    OVL --> C3["C3 target weights"]
```
Specs: SPEC-05, SPEC-12.

## 6. Risk (L5)
```mermaid
flowchart LR
    PANEL["Panel + reference + secmaster"] --> FM["risk/factor_model.py<br/>joint WLS · sector sum-to-zero<br/>EWMA + Newey-West"]
    FM --> COV["covariance used by construction"]
    FM --> ATTR["research/attribution.py<br/>G2b gate"]
    MEAS["measures.py<br/>VaR · CVaR · drawdown"] --> REP["risk report · brief"]
    EXP["exposure.py"] --> REP
    STRESS["stress.py · drift.py (PSI)"] --> REP
    LIM["limits.py<br/>RiskLimits"] -.-> PRE["execution/pretrade.py"]
    RULES["rules.py<br/>daily loss · drawdown · reject streak · slippage"] -.->|"breach"| KS["killswitch.py<br/>latched, persisted"]
    KS -.->|"blocks"| RUNNER["live/runner.py"]
    COSTS["costs/models.py<br/>half-spread + commission + √impact"] --> BT["backtest · TCA"]
```
Specs: SPEC-05, SPEC-08 §08.5, SPEC-10.

## 7. Backtest engine
```mermaid
flowchart LR
    C3["C3 target weights (decided at close t)"] --> ENG["backtest/engine.py"]
    PANEL["Panel: open/close/adj_factor/volume"] --> ENG
    ENG --> S1["1 · corporate actions<br/>(shares × factor ratio)"]
    S1 --> S2["2 · delistings<br/>last close × (1 + delisting return)"]
    S2 --> S3["3 · trade at open t+1<br/>share count fixed at decision close"]
    S3 --> S4["4 · ADV participation cap<br/>residual carry"]
    S4 --> S5["5 · costs (CostModel)<br/>borrow · cash rate"]
    S5 --> RES["BacktestResult<br/>equity · returns · positions · trades"]
    RES --> MET["backtest/metrics.py<br/>Sharpe · DD · tail ratios"]
    RES --> TS["research/report.py<br/>tear sheet · cost grid · regimes"]
```
Rule: decide at close t, trade at open t+1; P&L only from positions actually held. Specs: SPEC-06 §06.1, SPEC-08
§08.6–§08.7, SPEC-17 §17.1.

## 8. Research integrity
```mermaid
flowchart LR
    PRE["configs/prereg/*.yaml<br/>Prereg: hypothesis · grid · rules"] --> DEV["development window only<br/>(research.dev_end)"]
    DEV --> G1["research/ic.py<br/>G1 triage: IC vs random control<br/>HAC t · decay · FDR"]
    DEV --> BTR["backtest per trial"]
    BTR --> LEDGER[("research/ledger.py<br/>hash-chained trials + returns")]
    BTR --> G2B["research/attribution.py<br/>G2b residual IC · placebo"]
    LEDGER --> SEL["research/selection.py<br/>effective-K DSR · PBO · Reality Check · SPA"]
    SEL --> LOCK["research/lifecycle.py<br/>CandidateSet → lock (argmax)"]
    LOCK -.->|"refuses: exploratory · contaminated agent<br/>survivorship-unsafe · dirty tree"| LOCK
    LOCK --> HOLD{"one-shot holdout"}
    HOLD --> LIFE[("lifecycle.jsonl")]
    LIN["research/lineage.py · stats.py · cv.py · forensics.py"] -.-> DEV
```
Specs: SPEC-03, SPEC-11, SPEC-10 §10.4, SPEC-13 §13.5, SPEC-17 §17.1.

## 9. Execution and the daily run (L6–L7)
```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler
    participant R as live/runner.py
    participant J as State journal
    participant K as Kill switch / HALT
    participant P as pipeline (same strategy as backtest)
    participant T as execution/pretrade.py
    participant B as Broker (paper · live adapter)
    S->>R: run-daily (after close)
    R->>K: HALT file? shutdown level?
    R->>J: validate chain, already ran today?
    R->>B: reconcile: snapshot + fills since = broker positions?
    R->>R: preflight (data fresh/valid, canaries, approval, config hash)
    R->>P: Panel.as_of(today) → scores → target weights
    P-->>R: C3 targets (overlays, risk flags applied)
    R->>T: orders = targets − positions, basket checks incl. working orders
    T-->>R: accepted / rejected
    R->>J: decision_computed + order_intent (BEFORE sending)
    R->>B: submit (idempotent client order ids)
    B-->>R: acks
    R->>J: order_submitted · run_completed
    Note over R,K: risk rules run every session, a breach latches the kill switch
```
Supporting modules: `execution/orders.py` (C4), `oms.py` (state machine), `broker.py` (protocol, paper and
fault-injecting venues), `contract.py` (broker contract suite), `reconcile.py`, `journal.py`, `tca.py`;
`live/replay.py` (backtest ⇄ live parity), `live/qualify.py` (20 fault drills). Specs: SPEC-06, SPEC-08.

## 10. Governance and promotion
```mermaid
flowchart LR
    HP["holdout passed<br/>(lifecycle)"] --> SH["SHADOW"]
    SH -->|"N sessions · parity · TCA<br/>quantfund promotion"| PA["PAPER"]
    PA -->|"qualify: contract suite · 20 fault drills<br/>≥ 60 sessions · 0 recon breaks"| LV["LIVE"]
    APP["live/governance.py<br/>expiring approval tied to config hash"] -.->|"required"| PA
    APP -.->|"required + report sha256"| LV
    REGM["core/model_registry.py"] -.->|"no agent on pre-cutoff evidence"| APP
    LV -.->|"rule breach"| KS["kill switch latched"]
    KS -.->|"reset: operator + reason"| LV
```
Specs: SPEC-08 §08.4/§08.10, SPEC-13 §13.5.

## 11. Options
```mermaid
flowchart LR
    CH["option chain quotes"] --> FWD["options/forward.py<br/>parity forward + DF · Black-76 IV"]
    FWD --> CLEAN["surface.py clean_chain<br/>sanity + SVI residual outliers"]
    CLEAN --> SURF["surface.py<br/>SVI slices → SSVI surface<br/>arbitrage-free by construction"]
    SURF --> ARB["static_arbitrage_report<br/>calendar + Durrleman g"]
    FWD --> CAL["cf.py calibrate<br/>DE → L-BFGS-B on IV residuals"]
    CAL --> CF["cf.py Heston · Bates · Merton<br/>Lewis ⇄ COS pricers"]
    CF --> MC["montecarlo.py<br/>Heston full truncation"]
    FWD --> VAR["variance.py<br/>model-free variance · 30d"]
    VAR --> VRP["features/options.py<br/>VRP = IV² − HAR forecast"]
    BSM["bsm.py · iv.py · trees.py"] --> GH["greeks_harness.py<br/>one convention, all engines"]
    CF --> GH
    BOOK["book.py<br/>positions · Greeks"] --> BSM
```
Specs: SPEC-07, SPEC-14.

## 12. Operator surface
```mermaid
flowchart LR
    J[("state journal · approvals<br/>kill switch · HALT")] --> BRIEF["live/brief.py<br/>ACT · WATCH · INFO · OK"]
    L[("ledger · lifecycle")] --> BRIEF
    BRIEF --> CLI["cli.py<br/>quantfund brief"]
    BRIEF --> DASH["dashboard/app.py<br/>Strategies · Accounts · Operations<br/>Research · Notes"]
    DD["dashboard/data.py<br/>read-only views"] --> DASH
    J --> DD
    L --> DD
    DASH --> CTRL["dashboard/controls.py<br/>tighten · loosen · dry-run"]
    CTRL -.->|"trip · HALT · revoke · reset"| J
    CTRL --> AUD[("control_audit.jsonl · notes.jsonl<br/>preferences.json")]
    DOCS["devtools/docgen.py<br/>quantfund docs"] --> KG[("docs/reference/ · knowledge_graph")]
```
Specs: SPEC-15, SPEC-16.

## 13. Smart-money disclosure signals (SPEC-17)
```mermaid
flowchart LR
    F4["Form 4 (insiders)"] --> ACC["timed from EDGAR acceptance"]
    F13["13F (tracked funds)"] --> ACC
    D13["13D/G (activists)<br/>17c, not built"] --> ACC
    PTR["House PTRs<br/>data/congress.py"] --> NEXT["timed from the session after filing"]
    ACC --> RES["resolve tickers point-in-time<br/>exch_ticker · CUSIP via OpenFIGI"]
    NEXT --> RES
    RES --> FEAT["features: insider clusters · fund changes<br/>congress net buyers"]
    FEAT --> STRAT["strategies per source<br/>+ smart_money composite (17e)"]
    STRAT --> GATES["G1 · event study · G2b · costs/capacity<br/>ledger · lock · holdout"]
    SURV["survivorship stamp<br/>(delisting-aware prices only)"] -.-> GATES
```
Status: 17a (real-data prerequisites) and 17d (Congress trades) are built; 17b, 17c and 17e are specified.
