# quantfund

A spec-driven quantitative hedge fund system in Python (managed with `uv`). It covers the whole path from
point-in-time data to a dashboard: data, features, signals, portfolio construction, risk, backtesting, execution,
live operations, governance, an LLM agent layer and options pricing. The design comes from a synthesis of seven
books and a survey of 67 open-source quant repositories:

- Jansen, *ML for Trading* (3rd ed.)
- Bernut, *Algorithmic Short Selling* (2nd ed.)
- *Hands-On Financial Trading with Python* (2nd ed.)
- Strimpel, *Python for Algorithmic Trading Cookbook* (2nd ed.)
- *Developing HFT Systems*
- *Options Pricing with Python*
- *Building AI Agents for Finance*

Every module traces back to a spec (`docs/specs/SPEC-01…18`), and acceptance criteria `AC-xx.y.z` map to tests
(see the generated [traceability matrix](docs/reference/traceability.md)). **364 tests pass (7 skipped)**, and the leak linter reports 0 findings.

```
data (PIT, validated) → features (causal) → signals → target weights → risk overlays → backtest / live
                                                       ↑ the one contract between research and trading
```

> Everything runs offline by default, on a deterministic synthetic market with a small *planted* signal. All the
> numbers you see before you connect real data come from that synthetic market.

---

## System diagram

How every part connects. Solid arrows are data flow. Dotted arrows are gates and controls. Cylinders are
persistent stores; most are hash-chained journals, which can be appended to but never edited in place.

```mermaid
flowchart TB
    SRC["Data sources<br/>synthetic · CSV · yfinance · SEC EDGAR"]
    DATA["Point-in-time data layer<br/>validate · security master · reference · bitemporal facts"]
    STORE[("Versioned store<br/>+ raw archive")]
    FEAT["Features & labels<br/>causal only"]
    SIG["Signals<br/>strategy registry · ML · PIT signals"]
    AGT["Agent layer<br/>LLM proposals → deterministic gate"]
    PORT["Portfolio construction<br/>optimisers · overlays → target weights"]
    RISK["Risk<br/>factor model · limits · rules"]
    RES["Research integrity<br/>gates G1/G2b · deflation · PBO"]
    BT["Backtest engine"]
    LEDGER[("Research ledger<br/>+ lifecycle")]
    LIVE["Daily runner<br/>preflight · pre-trade · OMS"]
    BRK["Broker<br/>paper · live adapter"]
    JOURNAL[("State journal<br/>book · decisions")]
    GOV["Governance<br/>approvals · promotion ladder"]
    KS["Kill switch · HALT"]
    OPT["Options<br/>forward · SSVI · Heston · variance"]
    OPS["Operator surface<br/>CLI · daily brief · dashboard · control panel"]
    AUDIT[("Control audit<br/>· notes")]

    SRC --> DATA --> STORE --> FEAT --> SIG
    AGT --> SIG
    SIG -->|"scores"| PORT
    RISK --> PORT
    PORT -->|"target weights"| BT
    PORT -->|"target weights"| LIVE
    BT --> RES --> LEDGER
    LEDGER -.->|"holdout passed"| GOV
    STORE --> OPT -->|"VRP feature"| FEAT
    LIVE --> BRK --> JOURNAL
    LIVE --> JOURNAL
    GOV -.->|"approval required"| LIVE
    RISK -.->|"rule breach"| KS
    KS -.->|"blocks"| LIVE
    JOURNAL --> GOV
    JOURNAL --> OPS
    LEDGER --> OPS
    OPS -.->|"tighten · loosen"| KS
    OPS --> AUDIT
```

<details>
<summary><b>Detailed component diagram</b> (every module and contract)</summary>

```mermaid
flowchart TB
    %% ---------------- external sources
    subgraph EXT["External sources"]
        SYN["Synthetic market<br/>planted signal"]
        CSV["CSV / yfinance<br/>adapters"]
        SEC["SEC EDGAR<br/>XBRL · Form 4 · 13F"]
        LLM["LLM provider<br/>optional"]
    end

    %% ---------------- data layer
    subgraph DATA["L1 Data · point-in-time"]
        FETCH["Fetch → archive raw → transform<br/>cross-source check · canaries"]
        VAL["Fail-closed validators<br/>mutation-certified"]
        PANEL["Panel contract C1<br/>as_of views carry PIT companions"]
        SM["Security master<br/>validity intervals"]
        REF["Reference data C1b<br/>PIT sectors · shares out"]
        FACTS["Bitemporal facts C5<br/>fundamentals · insiders · 13F"]
        EVID["Evidence store<br/>knowledge-time stamped"]
    end

    %% ---------------- research
    subgraph RES["Research · integrity"]
        FEAT["Features & labels<br/>causal · fracdiff · regimes · VRP"]
        G1["Gate G1 triage<br/>IC vs random control · HAC · FDR"]
        BT["Backtest engine<br/>next-open fills · costs · ADV cap"]
        G2B["Gate G2b<br/>residual IC · placebo · exposures"]
        SELECT["Selection-bias suite<br/>effective-K DSR · PBO · Reality Check"]
        LOCK["Prereg → lock → one-shot holdout"]
        LINT["Leak linter<br/>static look-ahead checks"]
    end

    %% ---------------- signals / portfolio / risk
    subgraph SIG["L3 Signals & models"]
        STRAT["Strategy registry<br/>momentum · low-vol · ML · PIT signals"]
        AGENT["Agent layer<br/>snapshot · cache · abstain ≠ FLAT"]
        AGATE["Agent gate<br/>grounding · mandate · cutoff registry"]
    end
    subgraph PORT["L4 Portfolio"]
        CONS["Construction v2<br/>CVaR/CDaR LP · risk budgets · NCO · HERC · BL"]
        OVL["Overlays<br/>risk appetite · vol target · DD ladder · no-trade band"]
        TW["Target weights C3"]
    end
    subgraph RISK["L5 Risk"]
        FM["Factor risk model<br/>WLS · EWMA + Newey-West"]
        LIM["Limits · stress · PSI drift"]
        RULES["Event rules<br/>daily loss · DD · reject streak · slippage"]
        KS["Latched kill switch"]
    end

    %% ---------------- execution / live
    subgraph LIVE["L6–L7 Execution & live"]
        RUN["Daily runner<br/>calendar-gated · writer lock · preflight"]
        PRE["Pre-trade basket checks<br/>working-order reservations"]
        OMS["OMS · intent journal C4<br/>idempotent client order ids"]
        BRK["Broker protocol<br/>paper · fault-injecting · live adapter"]
        REC["Reconciliation<br/>snapshot + fills since"]
        TCA["TCA · parity replay<br/>qualification drills"]
    end

    %% ---------------- governance
    subgraph GOV["Governance"]
        APPR["Expiring approvals<br/>tied to config hash"]
        PROMO["Promotion ladder<br/>shadow → paper → live"]
    end

    %% ---------------- options
    subgraph OPT["Options"]
        FWD["Parity forward · Black-76"]
        SURF["Arbitrage-free SSVI surface"]
        CF["Heston / Bates / Merton<br/>Lewis · COS · calibration · MC"]
        MFV["Model-free variance"]
    end

    %% ---------------- operator surface
    subgraph OPS["Operator surface"]
        CLI["quantfund CLI"]
        BRIEF["Daily brief<br/>ACT · WATCH · INFO · OK"]
        DASH["Dashboard<br/>strategies · accounts · research · notes"]
        CTRL["Control panel<br/>tighten · loosen · dry-run"]
    end

    %% ---------------- persistent stores
    STORE[("Versioned Parquet<br/>+ raw archive")]
    LEDGER[("Research ledger<br/>+ trial returns")]
    LIFE[("Lifecycle journal")]
    JOURNAL[("State journal<br/>book · decisions")]
    APPJ[("Approvals journal")]
    AUDIT[("Control audit<br/>· notes")]

    %% data flow
    SYN --> FETCH
    CSV --> FETCH
    SEC --> FETCH
    FETCH --> VAL --> STORE --> PANEL
    SM --> PANEL
    REF --> PANEL
    FACTS --> PANEL
    PANEL --> FEAT --> STRAT
    PANEL --> FM
    EVID --> AGENT
    LLM -.-> AGENT
    AGENT --> AGATE --> STRAT
    STRAT -->|"scores C2"| CONS
    FM --> CONS
    CONS --> OVL --> TW
    TW --> BT
    TW --> RUN
    FEAT --> G1
    BT --> G2B
    BT --> LEDGER
    LEDGER --> SELECT --> LOCK --> LIFE
    LINT -.-> FEAT

    RUN --> PRE --> OMS --> BRK
    BRK --> REC --> JOURNAL
    OMS --> JOURNAL
    RULES -.->|"breach"| KS
    LIM -.-> PRE
    KS -.->|"blocks"| RUN
    APPR -.->|"required for live"| RUN
    APPR --> APPJ
    LIFE -.->|"holdout passed"| APPR
    JOURNAL --> TCA --> PROMO --> APPR

    PANEL --> FWD --> SURF --> CF
    FWD --> MFV -->|"VRP feature"| FEAT

    %% operator surface reads everything, writes only audited controls
    JOURNAL --> BRIEF
    APPJ --> BRIEF
    LIFE --> BRIEF
    KS --> BRIEF
    BRIEF --> DASH
    LEDGER --> DASH
    JOURNAL --> DASH
    TW --> DASH
    DASH --- CTRL
    CTRL -.->|"trip · HALT · revoke"| KS
    CTRL -.-> APPR
    CTRL --> AUDIT
    CLI --> RUN
    CLI --> BT
    CLI --> LOCK
    CLI --> APPR
```

</details>

### The life of a strategy

```mermaid
flowchart LR
    P["Preregister<br/>hypothesis · grid · rules"] --> D["Development window<br/>G1 triage · backtests · G2b"]
    D -->|"every attempt recorded"| L[("Ledger")]
    L --> K["Lock<br/>effective-K DSR picks one trial"]
    K --> H{"One-shot holdout<br/>prereg rules only"}
    H -->|"fail"| G["Graveyard<br/>kept, never retried"]
    H -->|"pass"| S["Shadow"]
    S -->|"N sessions · parity · TCA"| PA["Paper"]
    PA -->|"qualification: 20 fault drills,<br/>0 recon breaks, approval"| LV["Live"]
    LV -.->|"rule breach"| KSW["Kill switch latched"]
```

### What the control panel may do

| class | actions | requirement |
|---|---|---|
| tighten | trip the kill switch, write `HALT`, revoke an approval | operator name + reason |
| loosen | reset the kill switch, remove `HALT` | name + reason + type the strategy name |
| preview | dry-run today's decision | none (no lock, nothing written) |
| CLI only | grant approvals, real `run-daily`, `lock`, `holdout` | refused in the UI |

Every attempt, including refused ones, is appended to `<state_dir>/control_audit.jsonl`.

---

## What was built (roadmap)

Version 1 (SPEC-01…07) built the base layers. A survey of 67 open-source quant and finance repositories
(`docs/06_repo_survey.md`) found ten defects in our own code and seven themes worth adopting. Those became
SPEC-08…16, delivered in phases:

| Phase | What it added | Spec | Exit criterion |
|---|---|---|---|
| **v1** | Data, features and labels, research toolkit, models, portfolio, risk, backtest, execution, live runner, options | 01–07 | Every AC has a test |
| **0. Correctness** | Uniqueness weights fixed; intent journal + atomic state + writer lock; fill-aware reconciliation; working-order reservations; ADV participation cap | 08, 11 | Crash-point property test; overnight-fill scenario clean |
| **1. Measurement** | Random-control IC baseline; HAC vs naive t; leak linter; effective-K deflated Sharpe; PBO; Reality Check / SPA; preregistration; one-shot holdout lock; lineage | 11 | PBO on 200 noise variants ≈ 0.5; a second holdout run is refused |
| **2. Operations** | Broker protocol v2 + contract tests; execution modes and expiring approvals; event risk rules; backtest ⇄ live parity replay; TCA; fault-injecting paper venue; qualification gate | 08 | Parity replay daily-return correlation > 0.999 |
| **Brief** | Operator daily brief: one ranked, read-only list of what needs a human | 15 | Every check fails loud |
| **3. PIT data** | Bitemporal fact table; fetch → archive raw → transform; security master; PIT reference data; cross-source checks and canaries; mutation-certified validators; EDGAR timing | 09 | Restatement test: the original value is used before the amendment's acceptance |
| **4. Structure** | Factor risk model; G2b neutralisation gate; CVaR/CDaR LPs; risk budgeting; in-solver constraints; NCO + Marchenko-Pastur denoising; HERC; Black-Litterman; no-trade band; sleeve Kelly | 10, 12 | Planted-factor recovery corr > 0.95; bias statistic in [0.9, 1.1] |
| **5. New signals** | XBRL fundamentals (gross profitability), Form 4 insider net buying, 13F ownership breadth and crowding | 09 | Each signal has a ledger verdict; real-data verdicts are still pending |
| **6. Agents** | Evidence store; model training-cutoff registry enforced at lock, holdout, approval and promotion; prompt-cache audit; abstain ≠ FLAT; PIT memory; mandate; downgrade-only risk flags; read-only PIT tools (MCP) | 13 | No agent promoted on any pre-cutoff date |
| **7. Options v2** | Parity forward; Black-76; SSVI surface arbitrage-free by construction; Heston/Bates/Merton via Lewis and COS; calibration; Heston MC; model-free variance; HAR-ridge VRP feature; Greeks convention harness | 14 | Static-arbitrage checks pass on the fitted surface |
| **8. Operator surface** | Dashboard (strategies, accounts, research sweeps, operations, notes) and an audited control panel | 16 | Every view leaves state byte-identical; every control attempt is audited |
| **9. Smart money** (17a real-data prerequisites and 17d Congress trades built; 17b, 17c, 17e specified) | Form 4 roles/clusters/sells, 13F tracked-fund changes, 13D/G activists, Congressional trades, a composite, and a dashboard screener, all timed from public availability and gated like any strategy | 17 | Each component has a ledger verdict on real, delisting-aware data |
| **10. Data providers** | FMP and Equibles: prices (delisted included), corporate actions, fundamentals, insiders, Congress, short interest, fails-to-deliver, 13D/G; one schema registry for every dataset | 18 | Every provider frame validates against the schema; raw prices survive splits |
| **11. Runs, jobs, production** | Immutable run bundles with offline HTML tear sheets; scheduled jobs (one launchd tick) with retries, alerts and housekeeping; numbered production versions with checked promotion and rollback; dashboard run snapshot, runs, jobs and production views | 19 | `run-daily` trades only the promoted config; every job run is recorded and alerts on failure |
| **12. Broker adapters** (built against fake venues; real-account qualification pending) | Interactive Brokers, Alpaca and moomoo behind our `Broker` protocol: our order id in each venue's client-id field, positions by venue id, base-currency conversion, fills recovered after disconnects, end-of-day reconciliation per venue, an explicit open substitute where a venue lacks market-on-open, fake venues for tests | 20 | Each adapter passes the broker contract suite; each venue climbs the SPEC-08 ladder |
| **13. Market desk** | Dashboard Desk (indices, world markets, fear and greed composite, sector heatmap, news, unusual volume and options, smart money, Finviz, watchlist), Status (providers, news, brokers), Accounts by broker with rolling beta, Overview of every strategy | 21 | Every view reads files only; every page renders with and without data |
| **14. Autonomous agents** (specified) | Ops, Researcher, Analyst, Engineer and Reviewer agents in front of the existing gates, through an allowlisted gateway with a hash-chained agent journal, research budgets, protected paths, and capped auto-live under an operator capital policy | 22 | Agents never hold a loosening or trading tool; every action journalled; nothing goes live without a capital policy |

### Defects found in our own code (and fixed)

| # | Defect | Why it mattered |
|---|---|---|
| D1 | Label uniqueness counted `[start, end]` instead of `(start, end]` | Invented overlap; biased sample weights and effective N |
| D2 | Orders submitted *before* being journalled | A crash meant duplicate orders on restart |
| D3 | Non-atomic state writes, no writer lock | Torn JSON; overlapping cron runs interleaved writes |
| D4 | Reconciled stored positions against the broker's | With overnight fills, a guaranteed false halt on day 2 |
| D5 | Pre-trade checks ignored working orders; fills unlimited by ADV | Limits breached once open orders filled; capacity and Sharpe overstated |
| D6 | The last date in the data was treated as the period end | Live, every day looked like month-end, so a monthly strategy traded daily |
| D7 | Trades sized with the *next open's* price | Look-ahead the live system cannot have |
| D8 | Min-variance solver stopped at its starting point | Every "optimised" book was silently equal-weight |
| D9 | CVaR averaged every tie at VaR | The tail was diluted; the risk measure disagreed with the optimiser |
| D10 | `Panel.as_of` dropped the security master and reference data | Live and research views lost sectors and market caps (parity break) |

The full reasoning for each is in [docs/07_improvement_plan.md](docs/07_improvement_plan.md).

---

## Quick start

```bash
uv sync --extra dashboard
```

```bash
uv run pytest
```

```bash
uv run quantfund dashboard
```

The dashboard opens at http://127.0.0.1:8501. It is local only, because there is no authentication.

### Research → production, command by command

```bash
uv run quantfund research --config configs/momentum_research.yaml
```

```bash
uv run quantfund backtest --config configs/momentum_research.yaml
```

Each backtest also writes an immutable run bundle under `runs/<run_id>/` with HTML tear sheets (SPEC-19).

```bash
uv run quantfund runs-list
```

```bash
uv run quantfund cohort --family xs_momentum_v1 --config configs/momentum_research.yaml
```

```bash
uv run quantfund g2b --config configs/momentum_research.yaml --intended momentum
```

```bash
uv run quantfund lock --config configs/momentum_research.yaml
```

```bash
uv run quantfund holdout --config configs/momentum_research.yaml
```

```bash
uv run quantfund run-daily --config configs/momentum.yaml --dry-run
```

```bash
uv run quantfund brief --config configs/momentum.yaml --html reports/brief.html
```

```bash
uv run quantfund replay --config configs/momentum.yaml --sessions 250
```

```bash
uv run quantfund qualify --config configs/momentum.yaml
```

```bash
uv run quantfund options --S 100 --K 105 --T 1 --r 0.05 --sigma 0.2 --q 0.01
```

`uv run quantfund --help` lists all 27 commands, including `data`, `data-verify`, `edgar-fetch`, `edgar-timing`,
`secmaster-build`, `cusip-map`, `congress-fetch`, `approve`, `promotion`, `tca`, `kill`, `kill-reset`, `status` and
`risk`. `congress-fetch` needs `pdftotext` (`brew install poppler`).

### Documentation

The module reference, traceability matrix, layer dependency graph and knowledge graph are generated from the code,
specs and tests. Regenerate after changing code or docstrings (a test fails if they are stale):

```bash
uv run quantfund docs
```

### Optional extras

| extra | adds | install |
|---|---|---|
| `dashboard` | Streamlit, Plotly | `uv sync --extra dashboard` |
| `data` | yfinance adapter | `uv sync --extra data` |
| `ml` | LightGBM (needs `brew install libomp`) | `uv sync --extra ml` |

For SEC EDGAR, set `QF_SEC_USER_AGENT` in `.env` (see `.env.example`); for the paid providers set `QF_FMP_KEY` and/or `QF_EQUIBLES_KEY`. The SEC requires a contact string, and the
code never hard-codes one. Live use of the agent layer also needs the `anthropic` and `mcp` SDKs.

---

## Read the design first (top-down)

| doc | what it answers |
|---|---|
| [docs/01_first_principles.md](docs/01_first_principles.md) | Why the system is shaped this way: 12 laws derived from first principles |
| [docs/02_architecture.md](docs/02_architecture.md) | Layers, the data contracts, research and production data flow, ADRs |
| [docs/03_research_synthesis.md](docs/03_research_synthesis.md) | What came from which book, and how conflicts between books were resolved |
| [docs/04_validation_protocol.md](docs/04_validation_protocol.md) | Gates G0–G5 a strategy must pass before capital |
| [docs/05_operations.md](docs/05_operations.md) | Runbook: schedule, brief, dashboard, kill switch, incidents, promotion, going live |
| [docs/06_repo_survey.md](docs/06_repo_survey.md) | Survey of 67 quant/finance repos: verdicts, best ideas, red flags |
| [docs/07_improvement_plan.md](docs/07_improvement_plan.md) | Defects found, the seven themes, the phased roadmap |
| [docs/08_system_diagrams.md](docs/08_system_diagrams.md) | One diagram per layer (data, features, alpha/ML, agents, portfolio, risk, backtest, research, execution, governance, options, operator, smart money) |
| [docs/reference/codebase.md](docs/reference/codebase.md) | **Generated** module reference: every module's purpose, specs, public API, imports, users, stores and tests |
| [docs/reference/traceability.md](docs/reference/traceability.md) | **Generated** spec → acceptance criterion → test matrix, with untested criteria listed |
| [docs/reference/dependencies.md](docs/reference/dependencies.md) | **Generated** layer import graph and every exception to the dependency rule |
| [docs/reference/data_schema.md](docs/reference/data_schema.md) | **Generated** data schema: every dataset and state file we keep, with columns, keys, event and knowledge time, and how they join |
| [docs/knowledge_graph.html](docs/knowledge_graph.html) | **Generated** interactive knowledge graph (layers, modules, specs, ACs, tests, CLI commands, stores, docs); data in [knowledge_graph.json](docs/knowledge_graph.json) |
| [docs/specs/](docs/specs/) | SPEC-01…16, SPEC-18 and SPEC-19 (built), SPEC-17 (17a and 17d built), SPEC-20 (built against fake venues), SPEC-21 (built), SPEC-22 (specified), each with acceptance criteria mapped to tests |
| [docs/research/](docs/research/) | Per-book digests (~50k words) and full repo-group reviews (~48k words) |

## Package map

| package | responsibility | specs |
|---|---|---|
| `core` | typed config + config hash, exchange calendar, atomic JSON, writer lock, hash-chained journal, model-cutoff registry | 01, 08, 13 |
| `data` | Panel contract, validation, versioned store, adapters with raw archive, security master, PIT reference data, bitemporal facts, EDGAR ingest, fundamentals / insiders / 13F, evidence store, synthetic generators | 01, 09 |
| `features`, `labels` | causal transforms, vol estimators, momentum, regimes and relative series, fracdiff, fundamental features, options VRP; labels with uniqueness weights | 02, 11, 14 |
| `research` | IC/ICIR/decay, purged CV, PSR/DSR/MinTRL/FDR, hash-chained ledger, selection-bias suite, prereg/lock/holdout lifecycle, factor attribution (G2b), lineage, tear sheets | 03, 10, 11 |
| `models`, `signals` | split-aware preprocessing, ridge and GBM walk-forward; strategy registry (price, ML, PIT signals, agent strategies) | 04, 09, 13 |
| `agents` | schema, LLM client, snapshot, prompt cache, runner, grounding, gate, PIT memory, mandate, read-only PIT tools / MCP | 13 |
| `portfolio` | allocators, CVaR/CDaR/risk-budget optimisers, NCO/HERC/denoising, Black-Litterman, overlays, hygiene (no-trade band), sleeves and Kelly | 05, 12 |
| `risk`, `costs` | factor risk model, covariance, VaR/CVaR, exposures, limits, stress, PSI drift, event rules, latched kill switch; square-root impact costs | 05, 08, 10 |
| `backtest`, `execution`, `live` | next-open engine with decision-close sizing and ADV cap; orders, OMS, pre-trade checks, broker protocol and contract suite, reconciliation, TCA; daily runner, governance, parity replay, qualification, daily brief | 06, 08, 15 |
| `options` | BSM, IV, CRR, Monte Carlo (incl. Heston), parity forward, Black-76, SVI/SSVI surface, CF models and calibration, model-free variance, Greeks harness | 07, 14 |
| `dashboard` | read-only data layer, audited controls, preferences and notes, Streamlit app | 16 |
| `devtools` | static look-ahead / leakage linter | 11 |

## Things found while building (worth knowing)

* The *Options Pricing* book's ch4 test vector violates put-call parity, and its ch8 charm/color values carry
  sign errors. Finite differences confirm this, and the book's own repository later printed our corrected values
  (SPEC-07 errata).
* Measuring IC decay as `open[t+h]/open[t]` for a close-t score is a look-ahead, because it includes the known
  open→close move of day t.
* Net and gross limits must be checked on the whole post-trade basket, not order by order. Otherwise a
  dollar-neutral rebalance from flat is rejected leg by leg.
* The momentum family was preregistered, locked and given its one-shot holdout. It **failed** (holdout Sharpe
  −0.24 vs dev 1.00), and the lock means it can never be retried on that window. The system did its job.
* A Feller-condition penalty in Heston calibration biases every parameter when the surface implies a Feller
  violation, which is typical for equities. It is off by default.
* NumPy's complex `log1p` is inaccurate for tiny arguments. The Heston CF uses a series instead, so Heston
  converges to Black-Scholes as vol-of-vol → 0.
