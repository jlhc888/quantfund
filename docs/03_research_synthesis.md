# 03 — Research Synthesis: what we took from each book

Full per-book digests (≈50k words) live in `docs/research/digests/`. This page records **what was adopted, where it lives in the code, and how conflicts between books were resolved.**

## 3.1 Books read

| Short name | Book | Digest |
|---|---|---|
| ML4T | Stefan Jansen, *Machine Learning for Trading*, 3rd ed. (27 ch.) | `ml4t_notes.md` |
| Bernut | Laurent Bernut, *Algorithmic Short Selling with Python*, 2nd ed. | `short_selling.md` |
| Hands-On | *Hands-On Financial Trading with Python*, 2nd ed. (18 ch. + appx) | `hands_on.md` |
| Cookbook | Jason Strimpel, *Python for Algorithmic Trading Cookbook*, 2nd ed. | `cookbook_hft.md` |
| HFT | *Developing High-Frequency Trading Systems* (early access ch1–4) | `cookbook_hft.md` |
| Options | *Options Pricing with Python* (15 ch.) | `options.md` |
| Agents | *Building AI Agents for Finance* (12 ch.) | `ai_agents.md` |

(The PDF in the folder is ML4T 3e, identical to the HTML chapters.)

## 3.2 What each book contributes ("the best of")

| Book | Its unique strength | Adopted as |
|---|---|---|
| **ML4T** | The research *process*: PIT data, purged walk-forward, IC triage, trial accounting, DSR, cost models, risk control matrix, live parity, MLOps | `data.pit`, `research.cv`, `research.ic`, `research.stats`, `research.ledger`, `costs`, `risk.*`, `live.preflight`, `monitoring` |
| **Bernut** | Money management: relative series, regime blend, sizing formula, `risk_appetite` drawdown oscillator, exposure levers, trade journal | `features.relative`, `features.regimes`, `portfolio.sizing`, `portfolio.overlays.risk_appetite`, `risk.exposure`, `execution.journal` |
| **Hands-On** | Validation discipline: preregistration, holdout-once, forensic red flags, three-bucket decision, deployment hygiene | `research.forensics`, `research.stats.sharpe_diff_*`, `live.runner` (dry-run, gates), `docs/04_validation_protocol.md` |
| **Cookbook** | Factor evaluation (Alphalens-style), target-percent order API, IB architecture | `research.ic.quantile_returns/turnover`, `execution.orders.targets_to_orders`, `execution.broker.Broker` |
| **HFT** | System component decomposition: gateway / strategy / OMS / position server / kill switch; order state machine | `execution.oms`, `execution.pretrade`, `live` |
| **Options** | BSM + Greeks with dividends, CRR, MC, IV solver, golden test vectors | `options.*` with book test vectors as unit tests |
| **Agents** | Agent outputs as typed proposals behind deterministic gates | `signals.agent_gate` |

## 3.3 Conflicts and how we resolved them

| Topic | Disagreement | Resolution |
|---|---|---|
| Allocator | ML4T finds MVO(LW) occasionally best; Bernut finds EW beats all optimisers under stress | Default **inverse-vol**; EW & ERC/HRP available; MVO only with Ledoit-Wolf + caps. Allocator choice is a logged trial. Both agree: *no allocator rescues a weak signal.* |
| Risk overlay | ML4T: vol targeting; Bernut: "volatility is a signal, not a target", use drawdown | Both, layered: vol-target sets base gross; `risk_appetite` multiplies it by drawdown state. |
| Stops | Bernut: continuous resizing makes stops implicit; ML4T: ATR/MAE-calibrated trailing stops help where path asymmetry exists | Stops are an optional overlay calibrated via MAE; off by default. |
| Rolling WF window minimum | Hands-On ch10 says 4 yrs, Appendix B says 5 | Configurable; default **expanding** window unless ≥ 5 years per fold. |
| Rolling-consistency red flag | Ch11: <60% of rolling 3y windows beat benchmark; App B: <60% positive rolling 12m | Implement both; flag if **either** fails (stricter). |
| Sharpe red-flag threshold | Hands-On: >2 red flag; ML4T: 1.5–2 "strong but check", >2 "aggressive scrutiny" | Forensics flags at > 2.0 and warns at > 1.5. |
| Embargo size | LdP 1% of sample vs ML4T "only when training after validation" | Purge = label horizon (always); embargo configurable, default 1% of sample. |
| FX in relative series | Bernut's code divides by FX always — wrong for EURUSD-style quotes | Normalise FX to "local units per 1 fund currency" first, then divide. |
| Bernut ch6 simulator | Computes P&L after same-bar resize (look-ahead; kept deliberately) | Our engine earns returns on *prior* positions only. |
| GARCH → BSM (Options ch7) | Plugs %-scaled per-period vol into BSM | Rescale /100 and annualise ×√252 (documented in `options` spec). |

## 3.4 Ideas deliberately *not* adopted in v1 (and why)

* **Deep learning / foundation models for returns** — ML4T ch13 & ch20: rarely beat GBM/linear on price data, foundation models had negative OOS R². Extension point only.
* **RL for alpha** — ML4T ch21: avoid; RL is for execution/hedging.
* **Batch filters (Fourier, wavelets) in production** — Hands-On ch6: non-causal at the right edge.
* **Knowledge graphs, RAG** — ML4T ch22–23, Agents: research tools; out of v1 scope, interface reserved via `AgentSignal`.
* **Unconstrained full Kelly, averaging down, conviction sizing** — Bernut ch6.
