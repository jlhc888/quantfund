# 01 — First Principles

> Why the system is shaped the way it is. Every design decision in later documents traces back to one of the principles here. Each principle cites the book(s) it comes from (see `03_research_synthesis.md` for the mapping).

---

## 1. What a quant hedge fund *is*, reduced to its atoms

A hedge fund is a machine that turns **capital** into **more capital** by holding **positions** in **assets** over **time**. Everything else is detail. So we must answer four questions, in order:

1. **What do we hold?** (positions → *portfolio construction*)
2. **Why should holding it make money?** (*edge* → research, signals)
3. **How much can we lose while finding out?** (*risk* → sizing, limits, kill switches)
4. **What does it cost to change what we hold?** (*costs* → execution)

The profit of the machine over one period is, exactly:

```
PnL_t = Σ_i  w_{i,t-1} · r_{i,t} · NAV_{t-1}   −   costs_t(Δw)
         └─ what we held × what it did ─┘        └─ what changing cost ─┘
```

Three consequences fall straight out of this identity:

* **The positions that earn today's return are yesterday's positions** (`w_{t-1}`). A signal computed with today's close cannot earn today's return. Violating this is *look-ahead bias*, which every book calls the cardinal sin. → *Engine rule: decide at close t, fill at open t+1, earn from t+1.*
* **Costs are a function of change (`Δw`), not of holdings.** A strategy that changes its mind often pays often. → *Turnover is a first-class metric next to every return metric.*
* **NAV compounds.** Losses are multiplicative: a 50% loss needs a 100% gain to recover. → *Drawdown, not volatility, is the quantity that ends funds.*

## 2. Edge: why anything should work at all

Prices are set by competitive participants. If an obvious pattern paid reliably, it would be traded away. So any durable return must be **payment for something**. Paleologo's taxonomy (via ML4T ch6) ranks sources of edge by durability:

| Source | Why it pays | Durability |
|---|---|---|
| Risk compensation | You hold a risk others won't (value, carry, momentum crash risk, short-vol) | High |
| Liquidity provision | You trade when others must | High |
| Funding constraints | Others are forced to deleverage | Moderate, episodic |
| Flow predictability | Index rebalances, known calendars | Moderate |
| Informational advantage | You know/process faster | Low–moderate |
| Pure arbitrage | Mispricing with no risk | Very low |

**Principle E1 — Mechanism first.** Every strategy in this system must state *who pays us and why* before it is backtested. A pattern without a mechanism needs stricter statistical discipline (more holdout, more trials penalty). Hands-On's experiments showed the economically grounded rotations survived; the clever filters (Kalman, Fourier, ARIMA, LLM-scored Fed statements) did not.

**Principle E2 — Edge is a number.** Bernut: gain expectancy `E = W·avg_win − (1−W)·|avg_loss|` must be positive before any ratio matters. Grinold's fundamental law (ML4T ch7, ch17) tells us where that number comes from:

```
IR ≈ IC × √Breadth
```

`IC` is the rank correlation between our forecast and what happened; `Breadth` is the number of *independent* bets per year. A tiny IC (0.03–0.05 is good, 0.10 is excellent) becomes a real Information Ratio only through breadth. **Doubling IC is as hard as quadrupling breadth**, which is why the system is cross-sectional (many assets ranked against each other) rather than a single-asset market timer.

**Principle E3 — Edges decay.** McLean & Pontiff: published anomalies lose ~58% post-publication. The Adaptive Markets Hypothesis says edges wax and wane. → *The system monitors live edge continuously and has pre-committed retire triggers.*

## 3. Measurement: the backtest is a falsification test, not a proof

A backtest is **one draw from one historical path**. Its Sharpe ratio has standard error:

```
SE(SR) ≈ sqrt( (1 + ½·SR²) / T )        (per-period; Lo 2002)
```

Five years of daily data with true annual Sharpe 1 gives a 95% CI of roughly [0.1, 1.9]. Detecting a Sharpe *difference* ΔS takes about `(2.8/ΔS)²` years (Hands-On ch7) — 31 years for ΔS = 0.5. **Most comparisons are statistically inconclusive.** We design for that instead of pretending otherwise.

**The multiple-testing trap.** If you try N strategies with zero true skill, the best one's Sharpe is about `σ·√(2 ln N)`. 100 tries → best annual Sharpe ≈ 2.5 from pure noise. Therefore:

* **Principle M1 — Count your trials.** Every backtest run is logged in a *research ledger*. Promotion uses the **Deflated Sharpe Ratio** (Bailey & López de Prado), which deflates the observed Sharpe by the number of trials, skew and kurtosis.
* **Principle M2 — Preregister, then touch the holdout once.** Decision rules are written before results are seen; the final holdout is run exactly once (Hands-On ch9; ML4T ch6).
* **Principle M3 — Respect time.** Labels that look h days forward overlap; adjacent samples are not independent. Cross-validation must be *walk-forward*, with a **purge** of h trading days between train and test and an **embargo** after test (ML4T ch6/7). Random k-fold on time series is forbidden.
* **Principle M4 — Simple baselines are the bar.** Equal weight beats most optimisers (DeMiguel 2009; Bernut ch9; ML4T ch17). Ridge beats most deep nets on low-signal data (ML4T ch11–13). Every complex component must beat its simple counterpart *out of sample, net of costs*, or it is removed (knockout test).
* **Principle M5 — Suspicion scales with beauty.** Sharpe > 2, win rate > 65%, |MDD| < 0.5·CAGR, or profit concentrated in the top 10% of periods are red flags (Hands-On ch11). A forensic module checks these automatically — but passing them is necessary, not sufficient; the code must also be audited for shift errors and full-sample normalisation.

## 4. Data: point-in-time or nothing

A feature at time t may only use information *available* at t. Two times matter for every record: **event time** (when it happened) and **knowledge time** (`available_at`, when we could have known). Fundamentals are known weeks after the quarter ends; macro data is revised; index membership changes; companies delist (24% of a 3,199-stock universe over a few years, worth +3.5 to +15 pp of fake annual return if ignored — ML4T ch2).

**Principle D1 — Bitemporal storage.** Every stored record carries `available_at`. Every read is an `as_of(t)` read.
**Principle D2 — Survivorship-free universes.** Eligibility is decided *at each date* from data available then.
**Principle D3 — Validate and fail closed.** Data feeding execution is validated (monotonic timestamps, no negative prices, no stale bars, split-jump detection). Invalid data halts trading; it does not get "fixed" silently.
**Principle D4 — Raw and adjusted side by side.** Adjusted prices for returns; raw prices for order sizes, lots and stops.

## 5. Risk: survival first, optimality second

> "Variance is not risk; ruin is risk." — Bernut ch9

Volatility is a fine *measurement* of how much a portfolio wiggles. It is a poor *definition* of risk, because what ends a fund is a drawdown deep enough or long enough that capital or nerve runs out. Correlations go to 1 in stress, so diversification fails exactly when it is needed.

**Principle R1 — One master parameter: maximum drawdown tolerance.** Leverage is *derived* from it, not chosen. Bernut's `risk_appetite` oscillator maps current drawdown to a gross-exposure multiplier: full risk at the equity peak, minimum risk at the tolerance, smoothed and re-risked slowly (concave) or quickly (convex).
**Principle R2 — Size in units of risk.** Position size = risk budget ÷ risk per unit (volatility, ATR, stop distance). Never by "conviction" (Bernut ch6). Always round down.
**Principle R3 — Fractional Kelly as a ceiling, never a target.** Full Kelly on noisy estimates implies 30×+ leverage on ETFs (ML4T ch17). Use ≤ ½ Kelly as an upper bound.
**Principle R4 — Defence in depth.** Independent controls at trade, strategy, portfolio and system level (ML4T ch26). Each control has a metric, threshold, action, escalation path and reinstatement condition, all written down *before* deployment, calibrated on data not used to evaluate the strategy.
**Principle R5 — Hard limits live outside the model.** No model — ML or LLM — can override a risk limit. The risk engine has veto power; if it fails, the system halts rather than degrades (AI Agents ch12).

## 6. Costs: the silent killer

Every trade pays: commission + ½ spread + market impact. Impact grows with the square root of participation:

```
impact ≈ η · σ_daily · sqrt(Q / ADV)            (ML4T ch18; η ≈ 0.1–0.3 large-cap)
```

**Principle C1 — Costs in the loop, not after.** Costs are applied inside the simulator on every fill, and a cost-sensitivity grid (0.5×, 1×, 2×, 3×) is part of every report. If the edge only exists in the optimistic corner, it does not exist. The break-even cost `c* = E[gross return] / E[turnover]` is reported for every strategy.
**Principle C2 — The 5 bp rule.** If the edge dies at 5 bp one-way cost, there is no edge (Hands-On ch8).
**Principle C3 — Capacity is a constraint.** Max AUM ≈ participation cap × ADV / daily turnover.

## 7. Production: the same code, the same answers

The most common live failure is not a bad model but **technical divergence**: the live system computes something different from the backtest (ML4T ch25). Causes: different feature code, timing, data edge cases, order translation.

**Principle P1 — One code path.** The live runner calls the *exact* strategy function the backtest called. Research notebooks never deploy.
**Principle P2 — Signals emit target weights; execution emits orders.** The target-weight frame is the contract between research and trading (Hands-On ch13, Cookbook ch14, HFT ch2). Execution diffs targets against current positions, rounds to lots, and runs pre-trade checks.
**Principle P3 — The broker owns the truth.** Positions are rebuilt from fills and reconciled with the broker every cycle. Any discrepancy halts automated trading; auto-correction would turn record errors into trading errors.
**Principle P4 — Idempotent, fail-loud, calendar-aware.** A run on a non-trading day, or a second run for the same date, does nothing. A notification failure never loses the logged decision. A dead-man's-switch watchdog alerts when the run *didn't* happen.
**Principle P5 — Shadow → canary → full.** New versions run in shadow (decisions logged, not executed), then with a fraction of capital, then fully, with pre-defined promotion and rollback criteria.

## 8. AI agents: propose, never dispose

LLMs are useful for reading (filings, transcripts, news) and terrible at arithmetic and at knowing what time it is. **Principle A1:** agents produce typed, versioned, cited *proposals*; the deterministic core computes every number and takes every action. Agent outputs enter the portfolio as one more signal with its own risk budget, after passing the same validation gates as any other signal — and only on data dated after every model's training cutoff.

---

## Summary: the 12 laws of this system

1. Decide at t, trade at t+1. (No look-ahead.)
2. Every datum has an `available_at`; every read is `as_of`.
3. State the mechanism before the backtest.
4. Every model beats a simple baseline OOS net of costs, or is removed.
5. Count trials; deflate Sharpe; touch the holdout once.
6. Walk-forward with purge and embargo; never shuffle time.
7. Costs and turnover are inside the simulator, with sensitivity grids.
8. Size in units of risk; leverage derives from drawdown tolerance.
9. Hard limits live outside models and veto everything.
10. Signals → target weights → orders; one code path backtest-to-live.
11. Reconcile with the broker; halt on mismatch; fail loud.
12. Monitor edge decay live with pre-committed retire triggers.
