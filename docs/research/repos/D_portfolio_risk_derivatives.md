# D: Portfolio optimisation, risk, derivatives, strategy collections

Reviewer scope: Riskfolio-Lib, quantflow, Options-Pricing-with-Python (book code), options-premium-selling-dashboard ("Theta Harvest"), HedgeFundAnalysis, quant-trading, PyQuant-Newsletter, sunday-quant-scientist, Learn-Quant.

Method: I read the code statically from the shallow clones under `scratchpad/forks/<repo>`. I did not execute, install or import any repo code. For notebooks I parsed the JSON source and output cells. A few numbers (BSM values, risk-neutral win probabilities, finite-difference Greeks) were recomputed with my own standalone code, not repo code, to test claims. The baseline is our v1 design: SPEC-05 allocators (EW, inv-vol, ERC, HRP, MVO-LW) take only a covariance matrix; `risk.measures` has historical/parametric/Cornish-Fisher VaR and CVaR; SPEC-07 options covers BSM, IV, CRR and MC with flat vol and no surface.

---

## 1. Group summary

| Repo | What it is | Quality (1-5) | Verdict | Best idea in one line |
|---|---|---|---|---|
| **Riskfolio-Lib** | Large cvxpy portfolio-optimisation library: 30+ risk measures, risk budgeting, HRP/HERC/NCO, BL, factor constraints | 4 | **Adopt ideas** (re-implement a small subset) | CVaR and CDaR are LPs and EVaR is an exponential-cone program over return scenarios. Risk budgeting for any convex, positively homogeneous risk measure is `min R(w) s.t. bᵀlog w ≥ c`. |
| **quantflow** | Pydantic-typed library of stochastic processes with characteristic functions: Heston/Bates/double Heston, BNS, Fourier pricers (Carr-Madan, Lewis, COS), SVI/eSSVI, calibration, parity-implied forwards | 4 | **Adopt ideas** for the options module | Imply the forward from a spread-weighted put-call-parity regression near the money. Then fit an arbitrage-free eSSVI surface. Then calibrate Heston with a two-stage optimiser on IV residuals. |
| **Options-Pricing-with-Python** | Notebooks for the Packt book we already digested | 3 | **Reference only**; it settles our errata | The current repo code reproduces *our* corrected values (C=47.13/P=15.54; charm −0.102083/−0.111983). The printed book values come from earlier or mismatched code. |
| **options-premium-selling-dashboard** | FastAPI + Next.js short-put "edge score" scanner, with a v2 shadow engine | 3 | **Adopt process ideas; reject the performance claims** | Hysteresis-gated regime state machine, forward-VRP using a pooled ridge RV forecaster, block-bootstrap Kelly with disaster injection, a pre-registered trial registry. A ~79% win rate is what a zero-edge 20Δ put delivers by construction. |
| **quant-trading** | Scripts for TA strategies, pairs, a straddle, and a VIX calculator | 2 | Reference only (VIX calculator) | CBOE model-free implied variance: parity-implied forward, K₀, OTM strip with a two-zero-bid cutoff, and the 2/T·ΣΔK/K²·e^{rT}Q(K) − (F/K₀−1)²/T formula. |
| **PyQuant-Newsletter** | Short newsletter notebooks | 2 | Skip (vol-cone idea only) | Vol cones, i.e. realised-vol quantiles by horizon, as a cheap/rich test for options. |
| **sunday-quant-scientist** | Newsletter scripts (vectorbt, riskfolio, Kelly) | 2 | Skip (one strategy hypothesis) | Month-end Treasury (TLT) flow seasonality: a calendar effect with a plausible mechanism. |
| **Learn-Quant** | Teaching repo with 134 modules and 763 tests | 2 | Skip (has a demonstrable math bug) | Peaks-over-threshold EVT VaR/ES is fine as teaching code. Its Dupire local-vol is wrong. |
| **HedgeFundAnalysis** | One notebook of descriptive stats on EDHEC-style hedge-fund style indices, 1997-2021 | 1 | Skip | None. Style indices carry smoothing and backfill bias the notebook ignores. |

---

## 2. Per-repo analysis

### 2.1 Riskfolio-Lib (quality 4/5): the strongest repo in the group

**Purpose.** A broad convex-optimisation toolkit for allocation. Everything goes through one stateful `Portfolio` object (`riskfolio/src/Portfolio.py`, 6.7k lines) and one `HCPortfolio` object (`HCPortfolio.py`). They are fed by estimators in `ParamsEstimation.py`, risk functions in `RiskFunctions.py` and constraint builders in `ConstraintsFunctions.py`. It is built on cvxpy, defaulting to the CLARABEL solver with SCS/ECOS fallbacks.

**Architecture.** `Portfolio.optimization(model, rm, obj, kelly, rf, l, hist)` builds every risk measure's auxiliary variables on each call and then attaches only the selected one. `model` is Classic, Factor-model or Black-Litterman. `obj` is MinRisk, MaxRet, Utility or Sharpe. Constraints are class attributes: budget, short budget, cardinality, turnover, tracking error, linear `A w ≥ B`, factor-exposure constraints, upper bounds on each risk measure, and network/cluster constraints. Max-Sharpe uses the Charnes-Cooper homogenisation: a scale variable `k`, with every constraint multiplied by `k` (see the `* k` terms at `Portfolio.py:2886-2950, 3058-3075`). That is why ratio objectives with CVaR or drawdown stay convex.

**Best ideas, with evidence.**

1. **Scenario-based tail and drawdown measures as LP/conic constraints** (`Portfolio.py:2240-2346`). These run over a T×N matrix of historical (or bootstrapped) return scenarios:
   - *CVaR (Rockafellar-Uryasev):* minimise `VaR + (1/(αT))·Σ z_t` subject to `z_t ≥ 0` and `z_t ≥ −r_tᵀw − VaR`. This is a pure LP.
   - *CDaR:* introduce cumulative-return high-water variables `U_t ≥ U_{t−1} − r_tᵀw`, `U_t ≥ 0`, `U_0 = 0`. Then CDaR = `DaR + (1/(αT))·Σ ζ_t` with `ζ_t ≥ U_t − DaR`. Max drawdown is `M ≥ U_t` and average drawdown is `mean(U)`. All linear. Caveat: drawdown is defined on the *uncompounded* cumulative sum of returns (the "Abs" variants, `RiskFunctions.py:787-1111`). That is the price of linearity, and it differs from our compounded `drawdown_series`.
   - *EVaR (entropic VaR, Ahmadi-Javid):* `t + s·ln(1/(αT))` with exponential-cone constraints `(−r_tᵀw − t, s, u_t) ∈ K_exp` and `Σu ≤ s`. EVaR is the tightest coherent upper bound on VaR and CVaR derivable from the Chernoff inequality. EDaR applies the same construction to drawdowns.
   - All of these sit beside the same constraint stack, so "min CDaR subject to sector net ≤ x and turnover ≤ y" is a single convex solve.
2. **Generalised risk budgeting** (`rp_optimization`, `Portfolio.py:3531`, implementation around `:4387-4400`). For any convex risk measure R that is positively homogeneous of degree 1 (σ, CVaR, EVaR, CDaR), the risk-budget portfolio solves `min R(w) s.t. bᵀ log(w) ≥ c, w ≥ 0`, renormalised afterwards. The log constraint is written as an exponential cone. Because Euler's theorem gives `R = Σ w_i ∂R/∂w_i`, the first-order conditions make each risk contribution proportional to b_i. This is the principled generalisation of our ERC beyond variance. `Risk_Contribution` (`RiskFunctions.py:2426-2680`) verifies contributions by central finite differences on each weight (`d_i = 1e-4` or `1e-7`), which is a test approach we can copy. `frc_optimization` (`:5084`) budgets risk across *factors* using an SDP relaxation, and `rrp_optimization` (`:4462`) is relaxed risk parity (Gambeta-Kwon) as an SOCP.
3. **Factor and linear exposure constraints** (`ConstraintsFunctions.py:288 factors_constraints`, `:37 assets_constraints`). A DataFrame of rules ("factor MTUM ≥ 0.2", "sector Energy ≤ 10%") compiles to matrices `C w ≤ D` using the loadings matrix. This is exactly the missing link between our `risk.exposure` (which measures net beta and sector net *after* the fact) and our optimisers (which do not enforce them).
4. **Black-Litterman** (`ParamsEstimation.py:1113-1268`). Equilibrium `Π = δΣw_mkt`, τ = 1/T, and He-Litterman `Ω = diag(P τΣ Pᵀ)`. The posterior mean is `[(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹[(τΣ)⁻¹Π + PᵀΩ⁻¹Q]` and the posterior predictive covariance is `Σ + M`. The library also has augmented BL (assets plus factor views), Bayesian BL, and entropy pooling (`:1706`), which handles non-linear views on scenario probabilities. BL is the natural adapter from our score contract C2 to an expected-return vector.
5. **Hierarchical family beyond HRP** (`HCPortfolio.py:341-760`). It offers several codependence choices: Pearson, Spearman, Kendall, distance correlation, mutual information / variation of information, lower-tail dependence (`dist = −log(λ_L)`) and Gerber. It adds Ward linkage with optimal leaf ordering and DBHT. **HERC** splits risk equally across clusters, and **NCO** (`_intra_weights`/`_inter_weights`, `:684-757`) optimises within each cluster, collapses each cluster to one synthetic asset `W_intraᵀ Σ W_intra`, then optimises across clusters. The number of clusters comes from the two-difference gap statistic (`AuxFunctions.py:678`) or a standardised silhouette. NCO keeps the high-condition-number block of the covariance from contaminating the whole solution, which is its main justification.
6. **Covariance denoising** (`AuxFunctions.py:1217 denoiseCov`). It fits a Marchenko-Pastur density by KDE to find λ_max. Then it either replaces noise eigenvalues by their average ("fixed", which preserves the trace), zeroes them ("spectral"), or shrinks them. Optionally it *detones*, removing the market component, which is useful before clustering. Gerber statistics (`GerberStatistic.py`) give a robust co-movement estimator.

**Red flags.**
- **Turnover is elementwise.** `|w_i − w_bench,i| ≤ turnover` for each asset (`Portfolio.py:3068-3075`), not a bound on total traded notional. Ours must be `Σ|w − w_prev| ≤ τ`.
- **Optimiser-first culture.** Tutorials and downstream users (`sunday-quant-scientist/QS048`) optimise on full-sample `method_mu="hist"`. The library makes estimation error easy to maximise.
- **Engineering.** One huge mutable class that builds all ~30 measures on every call, with implicit attribute interactions (setting `network_sdp` clears `card`), ×1000 constraint scaling, and golden-file-only tests (`tests/test_portfolio.py`). The measure zoo outstrips what daily data can estimate.
- **Dependency weight.** cvxpy plus several solvers. CVaR and CDaR need only `scipy.optimize.linprog` (HiGHS), which we already have.

### 2.2 quantflow (quality 4/5): the best derivatives code in the group

**Purpose.** A typed (Pydantic, JSON-serialisable) library of continuous-time processes. Each process exposes a *characteristic exponent*, and pricing, calibration and vol-surface construction are built on that. It also has rates (Nelson-Siegel, Vasicek, CIR), TA filters (Kalman, EWMA, super-smoother) and data connectors (Deribit, Yahoo, FMP, FRED). Tests live in `quantflow_tests/` (about 40 files covering Heston, SSVI, parity, calibration and outlier removal).

**Architecture.** `StochasticProcess1D.characteristic_exponent(t, u)` → `Marginal1D` (`dists/marginal1d.py`) → three pricing methods selected by `OptionPricingMethod`: Carr-Madan (damped FFT), **Lewis** (`lewis_transform = φ(u − i/2)/(u² + 1/4)`, no damping parameter, `marginal1d.py:626`) and **COS** (`:299`). Prices are computed in *forward space* on a log-strike grid `k = log(K/F)` and interpolated. `OptionPricer` caches one `MaturityPricer` per TTM (`options/pricer.py:314-354`). The martingale correction is applied centrally (`characteristic_corrected`), so a process can be written driftless.

**Best ideas, with evidence.**

1. **Heston characteristic exponent in the numerically stable form** (`sp/heston.py:104-155`). With `κ̃ = κ − iuνρ` and `γ = sqrt(κ̃² + u²ν²)`, everything is written in terms of `e^{−γt}` (the "little Heston trap"-safe branch). `φ = (κθ/ν²)[2 ln c + (γ − κ̃)t] + v₀ b`. `HestonJ` adds a compound-Poisson jump exponent additively (Bates); `DoubleHeston` sums two independent variance factors. Since exponents add, jump-diffusions (`sp/jump_diffusion.py`) are simply `diffusion.exponent + jumps.exponent`, which is a clean way to support Merton/Kou jumps.
2. **Calibration design** (`options/calibration/base.py`, `heston.py`):
   - Calibration data are **(maturity, strike) entries holding both bid and ask**, and residuals are taken against the mid.
   - **`ResidualKind.IV`** inverts the model price to Black IV and fits in vol units, which is naturally scaled across moneyness. Points whose inversion fails are masked, and if fewer than half invert the parameter set is rejected with a large penalty. The alternative `PRICE` residuals use a capped `exp(λ·m²)` wing weight to mimic 1/vega.
   - **Two-stage optimiser.** L-BFGS-B on the scalar cost finds the basin, then `least_squares(method="trf")` with bounds refines. The docstring says Nelder-Mead while the code uses L-BFGS-B, a minor doc drift.
   - A **Feller penalty** `w·min(2κθ − ν², 0)²` is added as an extra residual, not a hard constraint. This is the right choice because equity surfaces often want Feller violated.
   - `DoubleHestonCalibration.warm_start` seeds the two factors by splitting at a maturity (short-dated factor vs long-dated factor).
3. **Forward and discount from put-call parity** (`options/parity.py`). Regress `(C − P)/S` on `K/S` across strikes. The regression is weighted by *inverse parity bid-ask spread* (with a floor of 0.1×median spread) and restricted to an iteratively widened band of convexity-adjusted moneyness around the crossing. Iterate until the forward is stable to 1e-5. This removes the need to know dividends or borrow: the market tells you F and DF. It directly addresses the AAPL dividend issue we see in the book code (§2.3).
4. **Arbitrage-free surface parameterisation** (`options/ssvi.py`, `svi.py`):
   - eSSVI (Gatheral-Jacquier extended by Hendriks-Martini) with nodes (θ_τ, ψ_τ, ρ_τ).
   - No-calendar-arbitrage requires θ and ψ non-decreasing (validated in `model_post_init`). No-butterfly requires `ψ(1+|ρ|) < 4` plus the second condition. Interpolation between nodes is linear in θ, ψ and ρψ (Corbetta et al.), which preserves no-static-arbitrage.
   - `fit_surface` uses a "star" calibration that rejects infeasible candidates, so the output is arbitrage-free by construction.
5. **Outlier hygiene before fitting** (`options/surface.py:684-757 disable_outliers`). Pass 1 disables options whose IV bid-ask spread exceeds 20% of mid IV. Pass 2 fits a per-slice SVI and disables options whose residual exceeds 20% of mid IV, repeating twice and stopping if fewer than 5 remain. This is simple, robust and testable.
6. **Positivity-preserving CIR sampling.** The default is an implicit scheme (`sp/cir.py:127`), with Euler and Milstein available. This is the reference for our MC if we add stochastic vol.

**Red flags.**
- Heavy optional parts (a torch "deep IV factor model" in `options/divfm/`, app and frontend) are out of scope.
- Heston `sample_from_draws` is driftless (no `−½v dt`). It relies on the pricer's martingale correction, so reusing the paths for P&L simulation needs the drift added.
- The tooling is crypto/inverse-option centric (Deribit). American exercise and discrete dividends are not handled.
- Tests check moments and structure, not Heston prices against a published reference table.

### 2.3 Options-Pricing-with-Python (book code; quality 3/5)

**Purpose.** Chapter notebooks (ch03-ch15) for the Packt book we digested into SPEC-07: data collection from yfinance and FRED, BSM, trees, MC, IV/GARCH/SABR, Greeks, exotics, Crank-Nicolson, validation, portfolio and strategy P&L, cross-asset cases, and ML for pricing/IV. Outputs are saved in the notebooks.

**Errata verdict (the main question for this repo).**

- **ch4 BSM 273/250 (C=45.04 / P=7.97 in print).** The repo's `ch04/B37441_ch04.ipynb` cells 10-14 call `mb_black_scholes(273, 250, 1, 0.035, 0.28)`. Two implementations (canonical and compact) both print **C=47.13, P=15.54**, and the notebook's own parity check prints `LHS (C−P) = 31.5986 = RHS`, difference 0.000000. So the **code agrees with our AC-07.1.1**, and the printed figures do not come from this code. My forensic reconstruction (own code) is as follows:
  - C=45.04 corresponds to σ≈0.257 and P=7.97 to σ≈0.195 at the same inputs, so no single σ produces both numbers. They are not one consistent BSM evaluation.
  - The same chapter prices the market-IV case (cell 34: call σ=0.267, put σ=0.272) as **C=45.94, P=14.80**, against AAPL Dec-2026 250 market mids of about 45.9 and 14.8 (cell 23).
  - The ch06 MC notebook prints a European call of **7.973** (S=100, K=105).
  - The most likely explanation is a manuscript transcription error: 45.94 became "45.04" (one digit), and 7.97 was pasted from the ch06 MC output.
  - Either way, our erratum stands. One related point is worth recording: the book ignores AAPL's dividend (q=0) and uses American quotes. That is why the "matched" call and put IVs differ (0.267 vs 0.272) and why market C−P (≈31.1) is below S−Ke^{−rT} (31.60). Parity-implied forwards (§2.2, item 3) fix this.
- **ch8 charm.** The repo's `ch08/B37441_ch08.ipynb` cell 5 `mb_charm` now prints **charm call −0.102083, put −0.111983** (cell 7 output), which is *exactly our corrected values*. The values printed in the book (−0.112426 / −0.102525) are reproduced by flipping the sign of the dividend term `±q e^{−qτ}N(±d1)` in both legs. I checked this arithmetically: common term ≈ −0.10725, and the q-term is ≈0.00517 for the call and ≈0.00473 for the put. So the book was typeset from an earlier version of the function with that sign bug, and the repo has since been fixed. Our finite-difference test (∂Δ/∂T = +0.102083 for the call, so charm = ∂Δ/∂t = −0.102083) agrees with the repo.
- **ch8 color.** The repo prints **color = −0.010357**. My central difference gives ∂Γ/∂T = −0.010357, so the book code reports color as **∂Γ/∂T (maturity convention)**, while charm is reported as ∂Δ/∂t (calendar convention). The book's sign conventions are **internally inconsistent** (inherited from the common Wikipedia table). Our SPEC choice (all time derivatives as ∂/∂t, so color = +0.010357) is the consistent one. Keep it, and document both conventions in the docstring.
- **Theta convention check.** ch04's `mb_numerical_theta` computes `(V(T−dT) − V(T))/dT`, i.e. ∂V/∂t, matching our annual theta. No erratum there.

**Other notes.**
- ch07's "SABR fit" just plots Hagan's formula with fixed parameters. Nothing is fitted.
- ch14's ML pricing model has **target leakage**: it uses the market `implied_volatility` as a feature to predict the market price, and IV is a deterministic function of that price. It also uses random `train_test_split` on a single-day snapshot, so neighbouring strikes leak across folds. The reported R² is meaningless.
- ch07's GARCH is fitted on simulated noise. All of this is fine as pedagogy and not usable as method.

### 2.4 options-premium-selling-dashboard, "Theta Harvest" (quality 3/5)

**Purpose.** A daily after-close scanner over 33 US names. It scores "premium-selling edge" 0-100 from five additive components (VRP quality 30, IV percentile 25, term structure 20, RV stability 15, skew 10), applies hard gates (earnings ≤ 14d, backwardation, RV acceleration > 1.10, negative VRP caps the score at 54), and suggests 20Δ, 30-45 DTE naked puts or index credit put spreads. The stack is FastAPI (`backend/main.py`), SQLite (WAL) plus CSVs, and a Next.js frontend. A **v2 engine runs in shadow** (`backend/theta_core.py`, `forecast.py`, `gates.py`, `sizing.py`) and logs daily divergence from v1.

**On the "79.2% win rate".** The figure does not appear in the cloned README, references or code. The only literal "79.2" is an unrelated IV-percentile cell in `history/metrics-logs.md:2985`, and `docs/qa/` (where `scripts/naked_put_backtest.py` writes its report) is absent from the clone. So I cannot audit that exact number. The more important point holds whatever its source: **for this strategy a ~79% win rate is the zero-edge baseline.** By my own calculation, a 35-DTE short put struck at −0.20 delta has a risk-neutral probability of expiring out of the money of N(d₂) ≈ 0.76-0.78 for σ between 20% and 45%. Counting the premium cushion (a "win" is S_T > K − premium), the risk-neutral win probability is **≈0.80-0.82**. A fairly priced put with no variance risk premium at all would therefore "win" ~80% of the time. A 79.2% hit rate is at or slightly below what the option's own price implies, and is **no evidence of edge**. The signs of edge are expectancy and its tail: mean P&L per unit margin, the size of the worst loss relative to the average win, and P&L in down-market regimes.

To the repo's credit, `scripts/naked_put_backtest.py:500-520` says much of this itself. It warns that the 15-month window was a strong bull / V-recovery (SPY +23%), that overlapping daily entries are about 95% redundant (it reports an "effective" non-overlapping N), that fills at mid are optimistic, that the earnings gate is omitted, and that it covers only one regime. Remaining red flags:
- The guidance to take profits at 75% rather than 50% (`references/strategy_v1.md:265`, "PF 1.81 → 2.26") and the DTE choice (PF 0.90 at 30 DTE vs 1.81 at 45 DTE, `references/change-logs.md:32`) were **tuned on the same in-sample window**.
- The modelled 20Δ leg is BSM-priced from ATM IV plus skew (idealised).
- Hold-to-expiry ignores early assignment.
- Additive scoring "with no penalties" adds signals that are not independent (IV percentile and VRP share the numerator).

**Best ideas, with evidence (process and risk engineering, not alpha).**
1. **Hysteresis gate state machine** (`theta_core.py:228-300`). Separate enter and exit thresholds for term-structure slope and downside RV acceleration, `confirm_days` persistence, and a "transient" one-day-spike tag that triggers a blackout. A general cure for regime-flag whipsaw.
2. **Forward VRP with a pooled forecaster** (`theta_core.py:165-225`). One ridge regression across all tickers predicts `ln RV_fwd − ln v̄` from demeaned log-EWMAs at several horizons, a downside-variance share and a global factor. It refits monthly on an expanding window and adds a `+½σ²_resid` log-normal correction. `FVRP = IV30/σ_fwd`, z-scored, with a conservative veto `IV/max(σ_fwd, RV_trail)`.
3. **Block-bootstrap Kelly with disaster injection** (`theta_core.py:316-352`). P&L per unit margin is resampled in month blocks, and 2% of draws are replaced by 3× the worst loss. Any f that ruins a path is excluded. **f* = 0 is surfaced, never floored.** Size is multiplied by clipped downside-vol and FVRP-z dials, in Reg-T margin units (`margin_short_put`).
4. **Governance.** An append-only trial registry (`backend/trial_registry.py`): register *before* running with hypothesis, window, acceptance rule and config hash, and count every trial toward the DSR. Only three pre-registered confirmatory tests may change live behaviour. A frozen-`today()` replay runs history through the *production* scorer. The v2 engine runs in shadow with a divergence log.

### 2.5 quant-trading (quality 2/5)

TA strategy scripts (MACD, Heikin-Ashi, Parabolic SAR, Dual Thrust, London breakout) with no costs and same-bar fills. The pairs script's rolling Engle-Granger test on `[i−bw, i)` is causal, but its bands `z ± std(resid)` mix units. **The one keeper is `VIX Calculator.py`**, a faithful CBOE port:
- forward from the min-|C−P| strike;
- K₀ is the first strike ≤ F;
- OTM strip with a two-consecutive-zero cutoff;
- `σ² = (2/T)Σ(ΔK/K²)e^{rT}Q(K) − (F/K₀−1)²/T` (line 243);
- minute-level, holiday-aware time to settlement.

It uses prior settles because no bid/ask is available.

### 2.6 PyQuant-Newsletter (quality 2/5)

About 45 short notebooks. Red flags:
- The stat-arb notebook picks the lowest-p pair out of 36 tested in-sample (2014) and shows it over the same period.
- The PCA "alpha" notebook fits on the full sample.
- The IC notebook has a real bug: **longs and shorts are both `thirty_day_momentum.top(N)`**, so the book is long-long.

Only the vol-cone idea is useful, and its quantiles use the full sample, which is look-ahead if used as a signal.

### 2.7 sunday-quant-scientist (quality 2/5)

vectorbt and riskfolio scripts. Red flags:
- QS034 ranks by momentum over the same window it backtests and grid-searches 300 exit settings.
- QS048 runs max-Sharpe on full-sample µ.
- QS031 computes Kelly from about 25 annual observations.

One hypothesis worth registering: **QS028 month-end TLT flow** (short the first 5 days, long the last ~7). The mechanism is index duration extension and rebalancing demand. Its calendar `shift(-7)` is deterministic, so there is no data look-ahead, but it has no costs and the effect is widely published.

### 2.8 Learn-Quant (quality 2/5)

A clean teaching repo (763 tests; the backtest engine correctly lags signals). But **`Advanced Options Pricing/local_volatility.py` is wrong**:
- The numerator `dw_dT + 2rK·dσ/dK` mixes total-variance and σ derivatives.
- The denominator has a spurious term.
- On a flat 20% surface it gives local variance ≈ σ⁴T/K ≈ 1.6e-5, which the `max(·, 1e-4)` floor silently turns into a 1% local vol.
- It is untested (no `local_vol` in `z_tests/`).

The EVT POT/Hill code is fine for teaching.

### 2.9 HedgeFundAnalysis (quality 1/5)

One notebook of descriptive stats on 13 EDHEC-style hedge-fund indices (monthly, from 1997). It forward-fills missing returns, labels MAD as "STD", and ignores return smoothing (understated vol, inflated Sharpe) and backfill bias. Nothing to adopt.

---

## 3. Proposals for our system (ranked)

Ranking is by expected improvement in risk-adjusted return or robustness per unit of effort, given our v1 (daily cross-sectional equities). P1-P5 strengthen L4 PORTFOLIO and L5 RISK. P6-P10 grow the options module from "flat-vol calculator" into something that can value and risk-manage a real chain. P11-P14 are process and risk engineering.

### P1. Scenario tail-risk allocators: min-CVaR and min-CDaR (LP), with optional EVaR

- **Rationale.** Our allocators see only Σ, so they treat a ±2σ day symmetrically and ignore drawdown persistence. Our *governance* is drawdown-based (risk_appetite, a −5/−10/−15/−20% ladder). Allocating on variance while being judged and de-risked on drawdown is a mismatch. CVaR penalises only the loss tail. CDaR penalises sustained losses, so it prefers sleeves whose bad days don't cluster, which directly lowers the chance of hitting a ladder rung. Both are LPs over T×N scenarios, so they are cheap, globally optimal and deterministic. With Gaussian scenarios they collapse to min-variance, so we lose nothing when tails are normal. EVaR is the tighter coherent bound, worth having as a diagnostic.
- **Source.** Riskfolio `Portfolio.py:2240-2346`, `RiskFunctions.py:356, 556, 943`.
- **Fit.** `portfolio.allocators` (SPEC-05 §05.2) and `risk.measures` (§05.6: add `cdar`, `evar`, `edar`). This requires an interface change: allocators accept `returns` (a scenario matrix) as well as `cov`.
- **Interface.**
  ```python
  def min_cvar(returns: pd.DataFrame, alpha: float = 0.05, bounds=(0, 1), A=None, b=None,
               w_prev: pd.Series | None = None, turnover_max: float | None = None) -> pd.Series
  def min_cdar(returns: pd.DataFrame, alpha: float = 0.05, compounded: bool = False, **same) -> pd.Series
  def evar(r: pd.Series, alpha: float = 0.05) -> float      # 1-D convex dual: inf_z z*log(mean(exp(-r/z))/alpha)
  def cdar(r: pd.Series, alpha: float = 0.05) -> float
  ```
  Solve with `scipy.optimize.linprog(method="highs")`; no cvxpy needed for CVaR or CDaR.
- **Acceptance criteria.**
  - The LP objective equals `historical_cvar(returns @ w, α)` of the solution within 1e-8.
  - With i.i.d. Gaussian scenarios (T=20k), min-CVaR weights are within 0.02 L1 of min-variance weights.
  - `evar ≥ cvar ≥ var` on random samples (property test).
  - CDaR of the min-CDaR portfolio ≤ CDaR of the EW, inv-vol and ERC portfolios on the same scenarios.
  - Walk-forward on the synthetic generator with fat-tailed regimes: out-of-sample max drawdown is not worse than ERC in ≥ 60% of seeds. This is a robustness gate, not a hard win requirement.
- **Effort.** M. **Depends on.** Scenario window choice (trailing 2-3y plus optional stressed-window augmentation).
- **Risks.**
  - Scenario CVaR at α=5% on 500 days rests on 25 observations, which is noisy. Use α ≥ 5%, a long window, or bootstrapped scenarios, and always cap weights.
  - Uncompounded drawdown in the LP differs from our compounded drawdown. Document it, and measure realised results with the compounded one.
  - Corner solutions are likely, so the constraints in P3 are mandatory.

### P2. Generalised risk budgeting (ERC for CVaR, CDaR and EVaR, at asset and strategy-sleeve level)

- **Rationale.** ERC is our principled "no alpha view" allocator, but it equalises *variance* contributions only. For sleeves with option-like payoffs (short vol, trend), variance budgets mis-state tail risk. For any convex risk measure R that is positively homogeneous of degree 1, Euler's theorem makes `R = Σ w_i ∂_i R`, and solving `min R(w) s.t. bᵀ log w ≥ c` gives contributions proportional to b. It is one convex program with a unique solution. It is also the right tool for allocating *across strategies in the registry* (risk budgets by sleeve) rather than across names.
- **Source.** Riskfolio `rp_optimization` (`Portfolio.py:3531`, log-barrier at `:4387-4400`) and `Risk_Contribution` FD checks (`RiskFunctions.py:2426-2680`).
- **Fit.** `portfolio.allocators.risk_budget(...)`; a new `portfolio.sleeves` for cross-strategy allocation; SPEC-05 §05.2.
- **Interface.**
  ```python
  def risk_budget(returns: pd.DataFrame | None, cov: pd.DataFrame | None, budgets: pd.Series | None = None,
                  rm: Literal["mv", "cvar", "cdar", "evar"] = "mv", alpha: float = 0.05) -> pd.Series
  def risk_contributions(w, returns=None, cov=None, rm="mv", alpha=0.05, h=1e-6) -> pd.Series  # Euler via central FD
  ```
- **Acceptance criteria.**
  - With `rm="mv"`, the result matches the existing `risk_parity` within 1e-4.
  - For each rm, FD risk contributions divided by total risk equal the budgets within 1e-3.
  - Diagonal Σ with `rm="mv"` gives inverse-vol (AC-05.2.3 still holds).
  - Contributions sum to R(w) within 1e-6 (Euler check).
- **Effort.** M. Use scipy SLSQP on `min R(y) − c·Σ b_i log y_i`, or cvxpy as an optional extra. **Depends on.** P1 risk functions.
- **Risks.** CVaR contributions computed by FD on a discrete scenario set are piecewise constant, so smooth them by kernel or use the analytic `E[−r_i | portfolio loss ≥ VaR]` form. Budgets are themselves a parameter that can be overfit, so default to equal.

### P3. In-optimiser linear constraints: factor/sector exposure bands, an L1 turnover budget, and tracking error

- **Rationale.** Today `apply_constraints` repairs weights *after* optimisation by clipping, scaling and shifting legs. That breaks optimality and can break exposure targets: scaling the gross can re-introduce sector net. Encoding `C w ≤ D` (net beta band, sector net ≤ 35%, factor loadings within ±x) and `Σ|w − w_prev| ≤ τ` inside the optimiser gives the best portfolio *that is actually tradable*. The turnover budget is a direct cost control. Costs are our "silent killer" (first principles §6), and an explicit turnover bound converts the sqrt-impact model into a constraint the optimiser respects.
- **Source.** Riskfolio `factors_constraints` and `assets_constraints` (`ConstraintsFunctions.py:37, 288`), TE and turnover (`Portfolio.py:3040-3075`). **Fix their semantics:** use an L1 total budget, not per asset.
- **Fit.** `portfolio.constraints` gains `build_linear(constraints_df, loadings, sectors) -> (C, D)`. Allocators P1, P2 and `mean_variance` accept `(C, D, w_prev, turnover_max, te_max, bench)`. SPEC-05 §05.5 gets a "hard constraints in-solver, post-hoc repair only as a fallback, and log when the fallback fires" rule.
- **Schema.**
  ```python
  # one row per rule
  ConstraintRow = {"kind": "factor"|"sector"|"asset"|"net"|"gross", "name": str, "sign": "<="|">=", "value": float, "enabled": bool}
  ```
- **Acceptance criteria.**
  - The output satisfies every enabled row exactly (1e-9).
  - With `turnover_max=0`, the solution equals `w_prev`.
  - When the problem is infeasible, the solver returns a typed `Infeasible` result naming the binding rows, never silently relaxed weights.
  - Property test: random feasible rule sets are always satisfied.
- **Effort.** M. **Depends on.** P1 (LP plumbing); a beta/sector source (`risk.exposure` already has rolling beta).
- **Risks.** Infeasibility in live runs, so the preflight must fall back to the previous weights and alert rather than trade a repaired book. L1 turnover needs auxiliary variables (`t ≥ ±(w − w_prev)`), which is trivial in an LP but awkward in SLSQP.

### P4. Hierarchical family upgrade: NCO and HERC, cluster count by gap statistic, MP denoising and detoning

- **Rationale.** HRP's single-linkage bisection ignores cluster structure (it splits on the dendrogram order, not on clusters) and is unstable to small correlation changes. NCO solves small, well-conditioned problems inside clusters, then one small problem across clusters. That stops a near-singular block from blowing up the whole solution, which is the main way MVO-LW fails. Marchenko-Pastur denoising removes eigenvalues indistinguishable from noise (T/N ≈ 2-5 for us) while preserving the trace. Detoning before clustering stops the market mode from merging everything into one cluster.
- **Source.** Riskfolio `HCPortfolio.py:341-757` (codependence, linkage, `_intra_weights`, `_inter_weights`), `AuxFunctions.py:678 two_diff_gap_stat`, `:1217 denoiseCov`.
- **Fit.** `portfolio.allocators` (`nco`, `herc`) and `risk.covariance.denoise_mp(cov, q, kind="fixed", detone=False)`. Add to the SPEC-05 tables.
- **Interface.**
  ```python
  def nco(cov, returns=None, inner="min_variance"|"risk_budget"|"min_cvar", outer=same, k: int | None = None,
          linkage="ward", codependence="pearson"|"spearman"|"tail") -> pd.Series
  def denoise_mp(cov: pd.DataFrame, q: float, kind="fixed", detone=False, n_market=1) -> pd.DataFrame
  ```
- **Acceptance criteria.**
  - Block-diagonal Σ with k known blocks: the gap statistic recovers k, and NCO-minvar equals global min-var within 1e-6.
  - `denoise_mp` preserves the trace and the diagonal (variances), returns PSD output, and lowers the condition number.
  - Monte Carlo on synthetic block-correlated returns (T/N=3): out-of-sample realised variance NCO ≤ MVO-LW in ≥ 70% of seeds. This is the de Prado-style test we can actually run.
- **Effort.** M. **Depends on.** None. P1 and P2 are used as inner solvers if present.
- **Risks.** The cluster count is another hyperparameter, so fix the method and don't tune it. A detoned matrix is singular, so use it only for clustering and never invert it.

### P5. Black-Litterman as the bridge from scores (C2) to expected returns, including agent proposals as views

- **Rationale.** `mean_variance` currently needs a µ we don't credibly have. Raw score-to-µ maps produce extreme corner portfolios. BL starts from the equilibrium Π (zero-alpha prior: what the cap-weighted or ERC book implies) and tilts by views in proportion to their confidence. With no views it holds the prior, and with infinite confidence it hits the views exactly. That is a sane shrinkage of alpha toward zero. It also gives our `AgentSignal` gate (ADR-9) a quantitative home: an agent proposal becomes a view row with confidence → Ω entry, bounded by design.
- **Source.** Riskfolio `black_litterman` (`ParamsEstimation.py:1113-1268`; τ=1/T, `Ω = diag(PτΣPᵀ)`, posterior covariance Σ+M) and `augmented_black_litterman` (factor views).
- **Fit.** New `models/expected_returns.py` (L3, which produces µ), consumed by L4 allocators. Specified in SPEC-04/05.
- **Interface.**
  ```python
  def views_from_scores(scores: pd.Series, ic: float, vol: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]  # P, Q, Omega
  # Grinold: Q_i = IC * vol_i * zscore_i ; Omega from IC uncertainty
  def black_litterman(cov, w_eq, P, Q, Omega=None, delta=2.5, tau=None) -> tuple[pd.Series, pd.DataFrame]  # mu_post, cov_post
  ```
- **Acceptance criteria.**
  - P empty → µ = Π.
  - Ω → 0 → `Pµ = Q` within 1e-8.
  - Ω → ∞ → µ → Π.
  - The posterior covariance is PSD and ≥ Σ (PSD difference).
  - Unconstrained BL weights `(δΣ_post)⁻¹µ` equal w_eq when there are no views.
- **Effort.** S. **Depends on.** IC estimates from `research.ic` (G1).
- **Risks.** Using in-sample IC to scale Q is look-ahead, so the IC must come from prior folds only. δ and τ conventions vary, so fix them in config and log them.

### P6. Parity-implied forward and discount factor, and forward-space (Black-76) IV

- **Rationale.** Our IV solver needs r and q as inputs. For single stocks the true carry (dividends, borrow) is unknown and is the dominant source of call/put IV disagreement, as the book's own AAPL example shows (call 0.267 vs put 0.272, and market C−P ≈ 31.1 vs S−Ke^{−rT} = 31.60). Regressing (C−P) on K across near-ATM strikes, weighted by inverse parity spread, recovers F and DF directly from prices. The C−P ≈ DF·(F−K) relation holds for European options without any carry assumption. Then all IVs are computed in forward space and only from OTM options. This is the single biggest accuracy fix for the options module.
- **Source.** quantflow `options/parity.py` (`weights`, `calibrate_forward`). quant-trading `VIX Calculator.py: get_forward_strike` is the simple min-|C−P| version.
- **Fit.** New `options/forward.py`; `options/iv.py` gains `implied_vol_fwd(price, F, K, T, DF, kind)`. Specified in SPEC-07 §07.2.
- **Interface.**
  ```python
  @dataclass(frozen=True)
  class ParityQuote: strike: float; call_bid: float; call_ask: float; put_bid: float; put_ask: float
  def implied_forward(quotes: list[ParityQuote], spot: float, ttm: float, band_std: float = 1.0,
                      min_pairs: int = 3, max_iter: int = 5, tol: float = 1e-5) -> ForwardFit | None
  # ForwardFit(forward, discount, implied_carry=log(F/S)/T, n_pairs, residual_rms)
  ```
- **Acceptance criteria.**
  - On a synthetic European chain with r=4%, q=0.5% and bid/ask noise, F is recovered within 1 bp and DF within 1e-4.
  - With the fitted F, call and put IVs at the same strike agree within half the IV bid-ask.
  - The fit returns None when fewer than 2 pairs remain, never a fabricated F.
  - For American single-stock chains, use OTM only and flag the result `american_approx=True`.
- **Effort.** S-M. **Depends on.** A chain data schema (strike, expiry, bid/ask per side, timestamp, `available_at`), which belongs in SPEC-01.
- **Risks.** Early-exercise premium biases deep-ITM American puts, so the moneyness band matters. Stale quotes across strikes need a timestamp-consistency check.

### P7. Arbitrage-free vol surface: per-slice SVI, eSSVI surface, outlier pipeline and static-arbitrage checks

- **Rationale.** Pricing and Greeks off a flat σ misprice every non-ATM option. A bilinear grid like Learn-Quant's admits butterfly and calendar arbitrage, which makes model prices exploitable (by us against ourselves) and breaks any local-vol or MC use. eSSVI gives three interpretable parameters per maturity (ATM total variance θ, curvature ψ, correlation ρ) with simple sufficient no-arbitrage conditions: θ and ψ non-decreasing in T, and `ψ(1+|ρ|) < 4` plus the second butterfly bound. That makes the surface both smooth and safe to interpolate. The two-pass outlier filter keeps junk quotes from steering the fit.
- **Source.** quantflow `options/ssvi.py` (conditions, `fit_surface` star calibration, Corbetta interpolation), `options/svi.py`, `options/surface.py:684-757`.
- **Fit.** New `options/surface.py` (SPEC-07 §07.6). `OptionBook.greeks` takes a `VolSurface` instead of a scalar vol (sticky-strike by default, with sticky-moneyness as an option for scenarios).
- **Interface.**
  ```python
  class VolSurface(Protocol):
      def total_variance(self, k: np.ndarray, T: float) -> np.ndarray   # k = log(K/F)
      def iv(self, K: np.ndarray, T: float, F: float) -> np.ndarray
  def fit_ssvi(slices: list[SliceQuotes], forwards: dict[float, ForwardFit]) -> SSVI
  def check_static_arbitrage(surface, k_grid, T_grid) -> ArbReport  # Durrleman g(k)>=0, dw/dT>=0
  def clean_slice(quotes, max_iv_spread_frac=0.2, max_svi_resid_frac=0.2, repeat=2) -> SliceQuotes
  ```
- **Acceptance criteria.**
  - The fitted surface passes `check_static_arbitrage` on a 200×20 grid (Durrleman g ≥ −1e-10, ∂w/∂T ≥ 0).
  - On synthetic Heston-generated quotes, RMS IV error is ≤ 0.3 vol points across the 10-90 delta range.
  - The outlier filter removes ≥ 95% of injected 30%-off quotes and ≤ 2% of clean quotes.
  - Fitting is deterministic (same input, same parameters).
- **Effort.** M. **Depends on.** P6.
- **Risks.** eSSVI is too stiff for very short-dated earnings smiles (W-shapes), so flag those slices rather than force-fit them. Extrapolation beyond the quoted wings is a model choice and must be documented (Lee moment bounds).

### P8. Characteristic-function pricing engine plus Heston, Bates and Merton with a robust calibration loop

- **Rationale.** Scenario P&L needs vol that moves with spot, which flat-vol revaluation cannot give, and path-dependent payoffs need pricing consistent with the surface. Heston (ρ leverage, mean-reverting variance) plus jumps (short-dated skew) is the minimal standard set. One Lewis/COS pricer over characteristic exponents means each new model costs only a formula. IV-residual calibration with a Feller penalty and a two-stage optimiser converges reliably.
- **Source.** quantflow `sp/heston.py:104-155` (stable φ), `sp/jump_diffusion.py` (additive exponents), `dists/marginal1d.py:299-410, 626` (COS and Lewis), `options/calibration/base.py` and `heston.py` (ResidualKind.IV, L-BFGS-B → TRF, Feller penalty, masking of failed inversions).
- **Fit.** New `options/models/` (`heston.py`, `merton.py`, `bates.py`), `options/fourier.py` (`lewis_call`, `cos_call`), `options/calibrate.py`. MC gets `heston_paths` (full-truncation or QE scheme, with explicit −½v dt drift). Specified in SPEC-07 §07.7.
- **Interface.**
  ```python
  class CharExpModel(Protocol):
      def char_exponent(self, u: np.ndarray, T: float) -> np.ndarray   # log E[exp(i u X_T)], X driftless; pricer applies martingale correction
  def lewis_call(model: CharExpModel, k: np.ndarray, T: float, n: int = 256) -> np.ndarray   # forward-space, per unit forward
  def calibrate(model_cls, quotes: SurfaceQuotes, residual="iv", feller_weight=1e3, bounds=...) -> CalibrationResult
  # CalibrationResult(params, rmse_iv, n_used, n_masked, converged, optimizer_trace_hash)
  ```
- **Acceptance criteria.**
  - Heston with vol-of-vol → 0 and v₀=θ reproduces BSM within 1e-6.
  - Lewis vs COS agree within 1e-6, and both match published Heston reference prices (e.g. the standard Albrecher/Fang-Oosterlee test set) within 1e-5.
  - Heston MC (QE, 2e5 paths) is within 3 standard errors of Fourier.
  - Calibration on synthetic Heston quotes recovers parameters within 5%, with RMSE IV < 0.05 vol points.
  - Put-call parity holds on model prices to 1e-10.
- **Effort.** L. **Depends on.** P6 and P7 (cleaned quotes, forwards).
- **Risks.** Heston parameters are poorly identified (κ and ν trade off), so report parameter-stability diagnostics day over day and never trade on parameter moves. Calibration time must stay within the daily window, so cache and warm-start from yesterday.

### P9. Model-free implied variance and a forward-VRP feature

- **Rationale.** The variance risk premium is among the best-documented premia, with a clear mechanism (investors pay for crash insurance), and it predicts index returns (Bollerslev-Tauchen-Zhou). Measuring it properly needs a model-free IV (the CBOE strip) and a *forecast* of realised variance. Trailing RV overstates the premium in calm periods and understates it after spikes, a regime-correlated bias in the worst direction. Pooling the forecaster across names cuts estimation noise.
- **Source.** quant-trading `VIX Calculator.py` (strip formula, line 243). Theta Harvest `theta_core.py:165-225` (pooled ridge on log-EWMA features, log-normal correction, FVRP z-score, conservative `max(σ_fwd, RV)` veto).
- **Fit.** `options/mfiv.py` (`model_free_variance(chain, forward_fit, T)` plus 30-day interpolation); `features/volatility.py` gains `forecast_rv_pooled`; the feature `vrp_fwd` feeds L2 (equity cross-section and regimes) and any future options sleeve.
- **Interface.**
  ```python
  def model_free_variance(otm_quotes: pd.DataFrame, F: float, K0: float, T: float, DF: float,
                          zero_bid_stop: int = 2) -> float
  class PooledRVForecaster:  # fit on panel of (features_t, log RV_{t+h} - log vbar_t), expanding monthly refit
      def fit(self, X: np.ndarray, y: np.ndarray) -> None
      def predict_sigma(self, x: np.ndarray, vbar: float) -> float   # includes +0.5*resid_var
  ```
- **Acceptance criteria.**
  - On a synthetic flat-σ BSM chain with strikes ±4σ√T at 1% spacing, MFIV is within 0.2 vol points of σ. Truncation bias is reported when the wings are cut.
  - The forecaster passes purged walk-forward evaluation: out-of-sample QLIKE beats trailing RV30 on synthetic GARCH data and on real data in G2.
  - `vrp_fwd` enters the standard G1 triage (IC, decay, FDR) before any use.
- **Effort.** M. **Depends on.** P6 for F and K₀; option chain data.
- **Risks.**
  - Wing truncation biases MFIV downward for single names with sparse strikes. Restrict the feature to index/ETF underlyings at first.
  - VRP harvesting has negatively skewed payoffs, so its sleeve must be sized by P12 and stress-tested (2018-02, 2020-03), never by Sharpe.

### P10. Greeks convention harness and errata closure

- **Rationale.** Time-Greek sign errors cause real hedging errors, and the book code mixes ∂/∂t (charm) with ∂/∂T (color). One harness that checks every analytic Greek against finite differences of its *declared* derivative makes the errata permanent.
- **Source.** Book ch04 cells 51-58 and ch08 cell 5; §2.3 above.
- **Fit.** `tests/test_options_greeks_convention.py`, plus `options/bsm.py` docstrings. Update the SPEC-07 §07.1 errata to say the repo code now has the corrected charm, and that its color is ∂Γ/∂T.
- **Acceptance criteria.** On a grid (S/K 0.7-1.3, T 0.05-2, q 0-3%), FD agreement within 1e-4 relative. `color(convention="maturity") == −color(convention="calendar")`. The book's printed values are kept as xfail cases.
- **Effort.** S. **Depends on.** None. **Risks.** None.

### P11. Hysteresis-gated regime state machine (a generic component)

- **Rationale.** Any threshold rule applied to a noisy statistic flips back and forth near the threshold, and every flip costs turnover and whipsaw. This applies to the drawdown ladder, vol-target regime switches and Bernut regimes used as gates. Separate enter and exit thresholds plus an N-day confirmation cut the flip rate by an order of magnitude at the cost of a bounded delay. The "transient" exemption keeps a single outlier day from triggering a multi-day regime.
- **Source.** Theta Harvest `theta_core.py:228-300` (`GateState._confirm`, `g2_*_in/out`, transient blackout).
- **Fit.** `risk/gates.py` (new); used by `risk.killswitch` ladder steps *below* HALT (HALT and FLATTEN stay instantaneous and latched, per ADR-8) and by `portfolio.overlays`.
- **Interface.**
  ```python
  @dataclass
  class HysteresisGate:
      levels: list[tuple[str, float, float]]   # (state, enter_at, exit_at) ordered by severity
      confirm_days: int = 2
      def update(self, x: float) -> str          # returns confirmed state; pure, serialisable state
  ```
- **Acceptance criteria.**
  - On a series oscillating ±ε around a threshold, the number of state changes is 0 when ε < (enter − exit)/2.
  - A step change is confirmed after exactly `confirm_days`.
  - State round-trips through JSON (persisted like the kill switch).
  - Escalation to HALT is never delayed (a test asserts HALT bypasses confirmation).
- **Effort.** S. **Depends on.** None.
- **Risks.** Confirmation delay on the way *into* risk-off costs money in fast crashes, which is why severe levels bypass it. Thresholds are parameters, so set them from first principles (fraction of strategy vol) and never tune them on the backtest.

### P12. Block-bootstrap Kelly with disaster injection for sleeve sizing ("f* = 0 is a signal")

- **Rationale.** Our `kelly_fraction` and `continuous_kelly` assume known moments. For skewed sleeves (short vol, carry), the sample almost never contains the true worst case, so plug-in Kelly oversizes. Resampling in month blocks keeps serial dependence. Injecting occasional losses of 3× the worst observed one forces the size to survive an unseen tail. Excluding any f that ruins any path makes ruin avoidance a hard constraint. Returning f*=0 (rather than flooring it) stops a dead strategy from being traded at a minimum size.
- **Source.** Theta Harvest `theta_core.py:316-372` (`kelly_base`, `dial_R`, `dial_O`, `contracts`).
- **Fit.** `portfolio/sizing.py: bootstrap_kelly(...)`, used by the cross-sleeve allocator (P2) as a *cap* on sleeve gross, not as the allocator itself.
- **Interface.**
  ```python
  def bootstrap_kelly(pnl_per_unit_risk: pd.Series, block: str = "M", n_boot: int = 2000, disaster_prob: float = 0.02,
                      disaster_mult: float = 3.0, grid=np.linspace(0, 2, 81), seed: int = 0) -> KellyResult
  # KellyResult(f_star, growth_curve, ruin_f_min, n_obs)
  ```
- **Acceptance criteria.**
  - Normal i.i.d. returns with no injection: f* is within 10% of µ/σ².
  - f* is non-increasing in `disaster_prob` and `disaster_mult` (property test).
  - All-negative P&L gives f* = 0.
  - Deterministic for a fixed seed.
  - Fewer than `min_obs` observations returns a cold-start floor flagged `cold_start=True`.
- **Effort.** S. **Depends on.** Realised sleeve P&L history (paper or live).
- **Risks.** It is still in-sample on the sleeve's own history. Use half-Kelly or less, and always pair it with the drawdown ladder.

### P13. Pre-registration in the ledger, plus champion/challenger shadow mode

- **Rationale.** The DSR is only honest if N counts every trial, including those abandoned. The only reliable way to get that is to write the trial *before* running it, with its acceptance rule and config hash, append-only. Shadow mode with a divergence log is the cheapest way to promote a new model: you collect live out-of-sample evidence on exactly the days where the change matters, without risking capital. These are process changes, but they move the probability that a promoted strategy is real.
- **Source.** Theta Harvest `backend/trial_registry.py`, `references/strategy_v2.md:205-216` (three confirmatory tests), the v2 shadow engine and divergence log, and the `frozen_today` replay through production code.
- **Fit.** `research/ledger.py` (exists) gains `register(...)` and `record_result(...)` with `registered_before_run`. The live runner gets a `shadow_strategies` list, logged next to production targets. Specified in SPEC-03 and SPEC-06; the validation protocol (doc 04) gets a G0 requirement for registration.
- **Interface.**
  ```python
  ledger.register(trial_id, hypothesis, data_window, acceptance_rule, config_hash) -> None  # fails if id exists
  ledger.record_result(trial_id, summary: dict, adopted: bool = False) -> None             # appends, never rewrites
  ledger.dsr_trials() -> int                                                                # counts all registered trials with results
  ```
- **Acceptance criteria.**
  - Recording a result for an unregistered id raises.
  - Rows are immutable (a hash chain, or append-only with a monotone sequence check).
  - The DSR uses `dsr_trials()`.
  - The shadow log has one row per (date, strategy) with target diff and hypothetical P&L, computed by the same engine.
- **Effort.** S. **Depends on.** The existing ledger. **Risks.** People bypass it by experimenting in notebooks. Mitigate with the policy that only ledger-registered trials can reach G4 holdout.

### P14. Baseline-adjusted hit-rate and payoff-asymmetry forensics

- **Rationale.** Win rate is the most abused statistic in strategy marketing. For short options the zero-edge win rate is set by the strike's delta (≈80% for 20Δ puts, §2.4), and a high hit rate with a large loss-to-win ratio can still mean negative expectancy. The forensic reports `hit_rate − baseline` together with expectancy, payoff ratio, worst loss / median win and the effective non-overlapping N. The baseline is the risk-neutral N(d₂) at the breakeven strike for options, or a block-bootstrap null for linear strategies.
- **Source.** §2.4; Theta Harvest `naked_put_backtest.py: effective_subset`.
- **Fit.** `research/forensics.py: hit_rate_report(trades, baseline=...)`.
- **Acceptance criteria.** Simulated fair-priced 20Δ puts under GBM give excess hit rate within ±2 percentage points of 0 and expectancy within 2 standard errors of 0. Effective N for daily-entered 35-day trades ≈ days/35.
- **Effort.** S. **Depends on.** The options module. **Risks.** None; this is pure measurement.

### Strategy hypotheses for the registry (not proposals to build; register at G0 and test)

- **Index VRP harvest (defined-risk).** Index put spreads, gated by FVRP > 1 (P9) and P11, sized by P12. Mechanism: insurance demand. Judge it on P&L per unit margin through 2018-02, 2020-03, 2022 and 2024-08, never on hit rate.
- **Month-end Treasury flow** (QS028). Mechanism: duration-extension and rebalancing flows. Test TLT/IEF with our costs and next-open fills, and expect decay.
- **VRP as a risk-appetite tilt** for the equity book, after G1 triage.

---

## 4. Do NOT adopt

| Item | Source | Why not |
|---|---|---|
| Riskfolio-Lib as a production dependency | Riskfolio | Stateful god-object, ×1000 scaling, golden-file-only tests. We need about 5% of it, so re-implement it with property tests and keep the library as a research cross-check. |
| Elementwise "turnover" | `Portfolio.py:3068-3075` | It bounds each asset's change, not traded notional. Use an L1 total (P3). |
| RLVaR/RLDaR, OWA/L-moment CRMs, kurtosis SDPs, worst-case box/ellipsoid MVO | Riskfolio | Estimation error on daily data swamps any benefit, and every extra knob is an overfitting surface. |
| Network/SDP/MIP cardinality constraints, DBHT | Riskfolio | They need fragile solvers, and our caps already control the name count. |
| Max-Sharpe on historical µ | Riskfolio tutorials, QS048 | Maximises estimation error. µ comes only via BL from OOS scores (P5). |
| Deep IV factor model (torch) | quantflow `divfm/` | Heavy, not arbitrage-free by construction, and no evidence it beats eSSVI. |
| ML pricing with IV as a feature; random splits on one snapshot | Book ch14 | Target and cross-strike leakage. |
| Fixed-parameter "SABR fit"; GARCH on noise | Book ch07 | Illustrations, not calibration. |
| Printed ch4 BSM and ch8 charm values | Book print | Wrong. The repo code now matches our corrections (§2.3). |
| Dupire local vol | Learn-Quant | Mathematically wrong (§2.8). If ever needed, derive it from eSSVI total variance (Gatheral w-form) with flat-surface tests. |
| Additive edge score, in-sample-tuned profit targets/DTE, the "~79% win rate" | Theta Harvest v1 | Overlapping components, in-sample parameters, and a win rate equal to the zero-edge baseline. Adopt the gates, forecaster, Kelly and governance only. |
| Naked single-name short puts | Theta Harvest | Gap risk plus margin spiral in a crash. Any vol selling should be defined-risk and index first. |
| TA indicator strategies | quant-trading, PyQuant | No mechanism, no costs, same-bar fills; they fail G0. |
| In-sample pair selection; full-sample PCA "alpha"; Kelly on ~25 annual observations; exit grid search | PyQuant, quant-trading, sunday-quant-scientist | Multiple testing, look-ahead, too few observations. |
| HF style indices as benchmarks | HedgeFundAnalysis | Smoothing and backfill bias. Unsmooth (Getmansky-Lo-Makarov) if ever used. |
