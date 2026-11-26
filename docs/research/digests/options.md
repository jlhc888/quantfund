# Digest: *Options Pricing with Python* (M. Bettaieb, Packt Early Access, 15 chapters)

Purpose: design knowledge for the options pricing / risk / hedging module of a Python quant hedge-fund system.

**Source note.** In the extracted text every displayed equation in the book was an image, so none survived. The formulas below are the standard forms that the book's code implements. Where code survived (trinomial probabilities, Crank-Nicolson coefficients, Greeks with dividend yield `q`, SABR/Hagan, MC/LSM settings) I checked the formulas against it. The book's numerical reference outputs are kept as **test vectors**, since they make good unit-test fixtures. Items marked **[digest add]** are my additions: standard practice or pitfalls the book skips or gets wrong.

---

## 1. Thesis in 5 bullets

1. **Discipline matters more than sophistication.** The book argues that models fail through bad data, skipped validation and use outside their intended scope, far more often than through bad maths. A simple model that has been rigorously tested beats a sophisticated one that has not.
2. **Data is the foundation.** Use mid prices, liquidity filters, maturity-matched rates, explicit dividends, and NaN for missing data, never 0. Keep frozen, reproducible snapshots of market data and make every assumption explicit.
3. **Black-Scholes-Merton is the benchmark and the common language.** Trees, Monte Carlo and finite differences are numerical routes to the same risk-neutral expectation. Each one must be cross-validated against BSM wherever BSM applies, and the user should choose the method by product feature: early exercise, path dependence, dimensionality or boundary conditions.
4. **Volatility is the dominant input, and Greeks are dynamic.** Implied vol must be solved for numerically, and the surface has a smile and skew. GARCH forecasts and SABR/ML surfaces answer different questions. Risk is spot × vol × time interaction, so it must be stressed and recomputed continuously, not read from a single snapshot.
5. **Machine learning and reinforcement learning complement classical models; they don't replace them.** ML fits surfaces and prices well across a cross-section. In a model-consistent world, an RL hedger still loses to BS delta hedging. Always benchmark against the analytical rule, avoid leakage, and judge models by stability and interpretability as well as by RMSE.

---

## 2. Chapter-by-chapter

### Ch 1 – Introduction (production framing)
- In production, pricing models feed trade capture, valuation, quoting, Greeks, risk reporting, hedging, P&L attribution, scenario analysis and regulatory reporting. They need clean inputs, version control, auditability, error handling, and clear ownership across front office, risk, technology and model validation.
- **Architecture principle:** keep market-data ingestion, pricing logic and risk calculation separate.
- **Workflow:** define the objective → validate and prepare data → implement modularly → test (payoff and boundary checks, Greek consistency across strikes and maturities, stress tests, cross-model comparison, multiple regimes) → backtest (pricing assumptions and hedging performance, not just strategies) → deploy and monitor.
- **Numerical pitfall:** deep ITM/OTM options hit numerical instability, tiny sensitivities and floating-point issues, so test extreme strikes explicitly.
- **Unit tests on controlled market snapshots** are as valuable as the model itself, because they catch regressions.
- Model risk usually comes from skipped validation, unstable data or out-of-scope use. Speculative positions get the same valuation rigor as hedges.
- Basic relations: American ≥ European. Call payoff max(S−K,0); put payoff max(K−S,0).

### Ch 2 – Option types and trading fundamentals
- **Exercise style by market** (useful as an instrument-master default):

  | Market | Typical style | Note |
  |---|---|---|
  | Listed single stock | American | dividend-driven early exercise |
  | Listed index | European | cash-settled |
  | Listed futures options (e.g. ES) | mostly European | exercise delivers a futures position |
  | OTC FX vanilla | European | |
  | OTC rates/swaptions | European | |
  | OTC commodities | mostly European | |
  | Exotics | European or bespoke | |
- Margin (SPAN-style exchange frameworks, ISDA SIMM) differs by broker, exchange and product. It is a first-class risk and capital input.
- **Exotic payoff definitions:**
  - up-and-out call: max(S_T−K,0)·1{max S_t < B}
  - cash-or-nothing: Q·1{S_T>K}
  - Asian average-price: max(A−K,0); average-strike: max(S_T−A,0)
  - lookback fixed: max(M_max−K,0); floating call: S_T−m_min
  - rainbow best-of: max(max(S1,S2)−K,0)
  - compound (call on call): max(C(t1)−K1,0)
  - chooser: max(C,P) at the choice date
  - Bermudan: exercise only on set dates
- **Directional sensitivities:** ↑S raises calls; ↑T raises value (usually); ↑IV raises calls and puts; ↑r raises calls and lowers puts; ↑q lowers calls and raises puts.
- **Greek units used in the prose:** vega per 1 vol point, theta per day, rho per 1%. Second-order Greeks named: gamma, vanna, charm, volga.
- **Strategies:** long call/put, covered call, protective put, verticals (debit/credit), iron condor, straddle, strangle, butterfly, calendar, diagonal.
- **Volatility views:** expect IV↑ → long straddle/strangle; expect IV↓ → short straddle/strangle or iron condor; term-structure view → calendar/diagonal.
- **Convention:** payoff diagrams are net of premium unless stated otherwise.

### Ch 3 – Gathering and preparing data
- **Pipeline:** scope → collect → clean → validate → model-ready inputs. The book calls its approach the "imperfect ladder": build with imperfect but well-understood data rather than waiting for perfect data.
- **Sources:**
  - yfinance: point-in-time chains only, no historical chains, IV method undocumented.
  - FRED Treasury Constant Maturity (TCM) par yields: one-day lag; used as the risk-free proxy.
  - CME/CBOE reference data: specs, settlements; the authority for futures options.
  - Brokers (IBKR etc.).
  - Institutional vendors: Bloomberg, OptionMetrics, IVolatility, LiveVol.
- **Required pricing inputs:** asset class, instrument, valuation date, spot (or forward/futures), style, type, expiry, strike, IV, rate curve, dividends. Futures options also need multiplier, settlement, tick size and carry.
- **Cleaning rules:**
  - Use **mid = (bid+ask)/2** as the primary price. Last trade is only a staleness and activity check.
  - Keep only contracts traded within the past month, within a strike band around spot.
  - **Keep NaN.** Missing IV is not zero vol.
  - Combine call and put IV per (K,T): average if both exist, otherwise take the one available.
  - Standardise the grid: linear interpolation across strikes within each maturity, then backward/forward fill at the edges.
  - Express the surface in moneyness (S−K)/S, or K/S.
  - Summary stats on a filtered "tradable" region: T ≥ 1 month, |moneyness| ≤ 10%.
- **Outliers:** z-score or percentile detection; visual checks (box/scatter); delete only clear errors; **winsorize** (e.g. 5/95); missing-value **indicator flags** instead of mean imputation; robust estimators.
- **Rates:** index the curve by tenor in days and select or interpolate by days to expiry. Par versus zero rates is acceptable for short-dated equity options. **[digest add]** Production should bootstrap zero curves and use discount factors.
- **Dividends:** S_adj = S − PV(divs), or use a continuous yield q.
- **Historical vol:** HV = std(ln(S_t/S_{t−1}), rolling 252) · √252.
- For ML use: chronological train/test split and feature normalisation.

### Ch 4 – Black-Scholes(-Merton)
**Formulas** (with continuous dividend yield q, or foreign rate / carry):
- d1 = [ln(S/K) + (r − q + σ²/2)T] / (σ√T)
- d2 = d1 − σ√T
- Call: C = S e^{−qT} N(d1) − K e^{−rT} N(d2)
- Put: P = K e^{−rT} N(−d2) − S e^{−qT} N(−d1)
- **Put-call parity:** C − P = S e^{−qT} − K e^{−rT} (with q=0: C − P = S − K e^{−rT}). Use it as a mandatory sanity check.

**Greeks** (n = standard normal pdf; units are per 1.00 change unless scaled):
- Delta: Δ_c = e^{−qT} N(d1); Δ_p = e^{−qT}(N(d1) − 1)
- Gamma: Γ = e^{−qT} n(d1) / (Sσ√T)
- Vega: ν = S e^{−qT} n(d1) √T. Divide by 100 for per-vol-point.
- Theta (per year; divide by 365 for daily, as the book does):
  - θ_c = −S e^{−qT} n(d1) σ/(2√T) − rK e^{−rT} N(d2) + qS e^{−qT} N(d1)
  - θ_p = −S e^{−qT} n(d1) σ/(2√T) + rK e^{−rT} N(−d2) − qS e^{−qT} N(−d1)
- Rho: ρ_c = K T e^{−rT} N(d2); ρ_p = −K T e^{−rT} N(−d2). Divide by 100 for per 1%.

**Assumptions:** European exercise; frictionless and efficient markets; constant r and σ; lognormal prices (so S ≥ 0); no dividends in the original model.

**Limitations and their fixes:**

| Limitation | Fix |
|---|---|
| No early exercise | CRR tree / Barone-Adesi-Whaley |
| Constant vol | Heston / SABR / local vol |
| Fat tails | GARCH, Variance Gamma, jumps (LTCM is the cautionary tale) |
| Stochastic rates | Hull-White / Vasicek |
| Dividends | BSM with q, or PV(divs) |
| Transaction costs | Leland |
| Commodities / carry / convenience yield | Black-76 on futures |
| Negative underlyings | not supported; needs another model, e.g. Bachelier **[digest add]** |

**Practice notes:**
- Round only for display. Keep full precision for valuation, aggregation, hedging and P&L.
- Choosing the volatility input dominates the price. A European model can be calibrated to American quotes through IV. Differences of 20–25% in the deep wings are normal, not model failure.
- Call and put IVs differ in real markets because of supply and demand; this produces the smile/skew. The equity skew is negative.
- **Stress ladders:** spot ladder (K=275, T=1, r=3.5%, σ=28%; spot 75→500 in steps of 25) checks monotonicity, convexity and limits. A joint spot × vol grid (σ 8–48%) captures interaction effects.
- **Analytic vs finite-difference Greek check** (central differences): dS=0.01, dσ=0.01, dT=1e-4, dr=0.01. Differences should be ≤ ~4e-4. Time conventions must match.
- **Second-order Greeks named:** charm, vanna, vomma/volga, veta, speed, color, ultima, zomma.

**Test vectors:**
- S=273, K=250, T=1, r=3.5%, σ=28%: **C=45.04, P=7.97**; PCP residual ≈ 0.
- S=K=275, T=1, r=3.5%, σ=28%: Δc=0.6045, Δp=−0.3955, Γ=0.0050, vega=105.92, θc=−19.42/yr, θp=−10.13/yr, ρc=131.18, ρp=−134.36.

### Ch 5 – Binomial and trinomial trees
**CRR binomial:**
- dt = T/n; u = e^{σ√dt}; d = 1/u; p = (e^{(r−q)dt} − d)/(u − d) (the book uses q=0)
- Nodes: S_{i,j} = S0 u^{j} d^{i−j}
- Backward step: V = e^{−r dt}[p V_u + (1−p) V_d]
- **American:** V = max(intrinsic, continuation) at every node. This max is the only change from European.
- p is a pricing probability, not a forecast.

**Variants:** Leisen-Reimer (accurate for short-dated options, smooth convergence), Tian (moment matching), Trigeorgis (log-transformed), Kamrad-Ritchken trinomial.

**Trinomial (exact from the book's code):**
- dx = σ√(3dt); ν = r − σ²/2
- p_u = ½[(σ²dt + ν²dt²)/dx² + ν dt/dx]
- p_d = ½[(σ²dt + ν²dt²)/dx² − ν dt/dx]
- p_m = 1 − p_u − p_d
- Nodes: S0·e^{i·dx}
- V = e^{−r dt}(p_u V_u + p_m V_m + p_d V_d)
- **Guard:** raise an error if any probability is < 0 ("increase n").

**Convergence** (S=100, K=105, T=1, r=5%, σ=20%; BS C=8.0214, P=7.9004):

| n | Binomial call | Trinomial call |
|---|---|---|
| 2 | 8.0812 | 7.9121 |
| 10 | 8.1763 | 8.1181 |
| 100 | 8.0262 | 8.0303 |
| 1000 | 8.0211 | 8.0223 |

- Errors are 1–2% for n ≤ 10 and below 0.1% for n ≥ 100. Prices oscillate and change sign at small n. Pure-Python n=1000 takes about 1.1 s (binomial) and 2.4 s (trinomial).
- **American put ≈ 8.74 vs European 7.90.** With no dividends, American call = European call.

**Default:** **one trading-day step (n ≈ 252 per year)** for vanillas and American exercise; finer steps for short-dated or intraday work. n is a business-process choice (exercise and rebalance frequency). Larger is not automatically better, because cost rises while the price has already converged.

**Greeks:** bump-and-reprice central differences (Δ ≈ [V(S+h) − V(S−h)]/2h; Γ ≈ [V(S+h) − 2V(S) + V(S−h)]/h²). Bump size trades approximation error against noise. Δ and Γ can also be read from the first tree nodes.

Other points: verify a 2-step tree by hand; the tree shows the replicating (delta-hedge) portfolio and gives discrete scenario distributions for risk. Always time the runs, because pricers are called millions of times in production.

### Ch 6 – Monte Carlo
**GBM under Q:**
- dS = (r−q) S dt + σ S dW
- S_{t+dt} = S_t · exp[(r − q − σ²/2)dt + σ√dt · Z]
- European estimator: V = e^{−rT} · (1/I) Σ payoff(S_T^{(i)})

**Book defaults:**
- M=1000 time steps, I=50,000 paths, `np.random.seed(1000)`.
- S0=100, K=105 → C=7.973, P=7.898 (vs BS 8.021/7.900).
- Path counts: **10k–100k for trading, about 5k for VaR**.

**Fat tails:** Student-t shocks with df=5, rescaled by √((df−2)/df) to unit variance → C=8.017, P=7.937 (heavier tails raise OTM value). **[digest add]** E[e^{σ√dt Z}] is no longer the lognormal value, so the forward drifts. Add a martingale correction so that E[S_T] = S0 e^{(r−q)T}, and test for it.

**American (Longstaff-Schwartz LSM):**
- Go backward in time. On **in-the-money paths only**, regress discounted future cash flows on a polynomial basis in S (degree 2, sklearn LinearRegression).
- Exercise when intrinsic > fitted continuation; discount step by step.
- Result: Am call 8.02, Am put 8.67 (tree: 8.74). The basis choice matters materially. **[digest add]** LSM is biased low; use separate regression and pricing paths for an unbiased estimate.

**Seeds** make the numbers reproducible but not the runtimes. The book only *mentions* variance reduction and quasi-MC; it doesn't implement them.

**[digest add] Standard forms:**
- **Antithetic:** for every Z, also use −Z; estimator = ½[f(Z) + f(−Z)].
- **Control variate:** V_cv = V_MC − β(Ĉ_MC − C_BS), with β = Cov(V, C)/Var(C), using the BS vanilla (or the geometric Asian for arithmetic Asians) as the control.
- Always report standard error = s/√I and a 95% CI.

**Uses:** VaR (most banks actually use historical simulation, with MC kept for complex books), credit, stress tests, P&L distributions of multi-leg strategies.

**Limitations:** compute cost, curse of dimensionality, sensitivity to assumptions, over-reliance, sampling noise.

**Mitigations:** parallel/cloud compute, antithetic / control variates / importance sampling, PCA, Sobol/Halton quasi-MC, sparse grids, governance and calibration, sensitivity analysis, backtesting.

### Ch 7 – Implied volatility and volatility models
**IV solve:** find σ such that f(σ) = BS(σ) − P_mkt = 0.
- The book uses **Brent (`brentq`) on [1e-6, 3.0]**. Liquid IVs usually sit at 10–80%.
- **[digest add]** Recommended routine: check no-arbitrage bounds first (call ∈ [max(S e^{−qT} − K e^{−rT}, 0), S e^{−qT}]); reject quotes below intrinsic. Use Newton (σ_{n+1} = σ_n − (BS−P)/vega) seeded with Brenner-Subrahmanyam σ₀ ≈ √(2π/T)·P/S, and fall back to Brent when vega is below about 1e-8 (deep ITM/OTM). Tolerance about 1e-8 on price; at most ~100 iterations. Solve OTM options only (puts below the forward, calls above).
- **Test vectors:** S=K=100, T=0.5, r=3%, σ=20% → C≈6.37 → IV recovered as 0.2000. AAPL S=273.08, K=275, T=30d, r=3.48%, mkt 8.50 → reprices exactly.

**IV dynamics:** IV rises into events and crushes afterwards; unexpected news spikes it. Short tenors react most, which shapes the term structure. Equity smiles are really smirks: the downside wing is steeper.

**Model taxonomy** (the models solve different problems):

| Purpose | Models |
|---|---|
| Cross-sectional surface fit | SABR, Dupire local vol, SLV, splines/kernels, arbitrage-free smoothing |
| Dynamics | Heston, Hull-White stochastic vol |
| Jumps | Merton, Bates |
| Time-series forecasting | GARCH, EGARCH, TGARCH |
| Data-driven | NN, SVR, gradient boosting, random forest |

**GARCH(1,1)** **[formula: digest add]**:
- σ²_t = ω + α ε²_{t−1} + β σ²_{t−1}
- Persistence α+β < 1; long-run variance ω/(1−α−β)
- The book fits `arch_model(returns, vol='Garch', p=1, q=1)`, forecasts horizon=10, and feeds the average forecast vol into BS. Its fit shows β≈0.93, α≈0.
- **Pitfall in the book:** it plugs a forecast of "0.98" directly into BS (giving price 38.05). `arch` works on returns scaled to percent and produces per-period vol. **Divide by 100 and annualise by √252** before pricing.
- GARCH gives a forecast of realised vol. It is a risk and forecasting input, not a market-consistent price.

**SABR** (Hagan 2002; implemented exactly in the book):
- dF = σ F^β dW; dσ = ν σ dZ; dW·dZ = ρ dt
- Implied vol: σ_B(K) = A · (z/x(z)) · C, where
  - A = α / [(FK)^{(1−β)/2} (1 + (1−β)²/24 · ln²(F/K) + (1−β)⁴/1920 · ln⁴(F/K))]
  - z = (ν/α)(FK)^{(1−β)/2} ln(F/K)
  - x(z) = ln[(√(1−2ρz+z²) + z − ρ)/(1−ρ)]
  - C = 1 + [(1−β)²α²/(24(FK)^{1−β}) + ρβνα/(4(FK)^{(1−β)/2}) + ν²(2−3ρ²)/24] · T
- At-the-money (F=K), use the special-case formula α/F^{1−β} · (1 + [...]·T).
- Example parameters: F=100, T=1, α=0.20, β=0.7, ρ=−0.4, ν=0.6. These must be calibrated, not chosen by hand.

**Heston** is described only, with no formula or code in the book. **[digest add]**
- dS = (r−q) S dt + √v S dW₁
- dv = κ(θ − v) dt + ξ √v dW₂; corr(dW₁, dW₂) = ρ
- Feller condition: 2κθ > ξ²
- Price via characteristic-function / Fourier integration.
- Calibrate (κ, θ, ξ, ρ, v₀) to the IV surface by least squares.

**Local vol** is named only (Dupire). **[digest add]** σ²_loc(K,T) = (∂C/∂T + (r−q)K ∂C/∂K + qC) / (½K² ∂²C/∂K²). It needs an arbitrage-free, smooth surface.

**ML for the IV surface:** learn (K/S or log-moneyness, T, S, r, …) → IV as a cross-sectional map. A linear baseline is too limited. **[digest add]** ML fits do not enforce no-arbitrage: check calendar monotonicity of total variance and butterfly convexity.

**Calibration and overfitting:** minimise the market-vs-model IV error, then run out-of-sample tests, cross-validation, parameter-stability checks and economic-sense checks.

**Model risk examples:** BSM for long-dated options; local vol for long-dated equity, where stochastic vol fits better. VaR is a quantile; ES (CVaR) is the mean loss beyond the VaR.

### Ch 8 – Greeks and sensitivity analysis
**Class design (worth copying):** `BlackScholes(S, K, r, T, v, q=0, t=0)`
- Validate S>0, K>0, v>0, T>t; τ = T−t.
- Methods: price, delta, gamma, theta, vega, rho, plus charm, volga, vanna, speed, zomma, color.
- `greeks_table()` returns both raw and convention-scaled values: theta/365, vega/100, rho/100.

**Second-order formulas (from the code, with q):**
- Vanna = −e^{−qτ} n(d1) d2/σ
- Volga = vega · d1 d2/σ
- Charm_call = −e^{−qτ} n(d1) · [2(r−q)τ − d2 σ√τ]/(2τσ√τ) − q e^{−qτ} N(d1). For the put, flip the sign of the last term and use N(−d1).
- Speed = −(Γ/S)(d1/(σ√τ) + 1)
- Zomma = Γ(d1 d2 − 1)/σ
- Color = −e^{−qτ} n(d1)/(2Sτσ√τ) · [2qτ + 1 + d1 · (2(r−q)τ − d2 σ√τ)/(σ√τ)]

**Test vector** S=100, K=105, T=1, r=5%, q=1%, σ=20%:
- C=7.491693, P=8.365799; Δc=0.517151, Δp=−0.472899; Γ=0.019718
- θc=−5.6375/yr (−0.015445/day); θp=−1.6336/yr
- vega=39.435 (0.3944 per vol point); ρc=44.22, ρp=−55.66
- charm c=−0.1124, charm p=−0.1025; volga=−1.5909; vanna=0.2838
- speed=−0.000252; zomma=−0.0994; color=−0.010357

**Sensitivity grids:** spot 70–140 (141 points), vol 5–60% (111 points), maturity 7 days to 2y (120 points), Δ and vega heatmaps over spot 80–125 × vol 10–40%.

**Standard scenario set:** base, spot ±5%, vol ±5 points, −30 days, rates +50bp.

**Hedging examples:** 10 calls at Δ 0.6 → sell 6 shares (× multiplier). Change in Δ ≈ Γ·ΔS. Change in value ≈ vega·Δσ (in points).

**Limitations:** Greeks inherit BS assumptions; vega is ambiguous under a smile (sticky-strike vs sticky-delta, **[digest add]**); Greeks are local, so jump risk escapes them; discrete hedging costs money; Greeks must be recomputed continuously.

### Ch 9 – Exotics
**Method by feature:**
- BS closed-form extensions: barriers (Reiner-Rubinstein), digitals.
- Trees with extra state: running average, barrier-hit flag; suited to discrete monitoring.
- MC: path-dependent and multi-asset (Boyle 1977).
- **PDE:** V_t + ½σ²S²V_SS + (r−q)SV_S − rV = 0, with boundary V(B,t)=0 for down-and-out. Strong in 1-D, poor in high dimensions.
- **Jump-diffusion** (Merton 1976): dS/S = (r − λk)dt + σdW + (J−1)dN, with k = E[J−1]. Matters most for digitals and barriers, where a gap can knock out or trigger.

**[digest add] Closed forms (digitals):**
- Cash-or-nothing call = Q e^{−rT} N(d2); put = Q e^{−rT} N(−d2)
- Asset-or-nothing call = S e^{−qT} N(d1); put = S e^{−qT} N(−d1)
- Parity: CoN call + CoN put = Q e^{−rT}.

**Book implementation:**
- Shared `simulate_gbm_paths(seed=42)`; barrier, Asian and floating lookback via MC with n_steps=252, n_sims=20,000; 2-asset correlated GBM rainbow; chooser by MC (n_outer=10,000) with a BS valuation at t_choice.
- Inputs: S=150, K=155, r=1%, σ=20%, T=1, B=180, t_choice=0.5, S2=145, σ2=25%, ρ=0.5.

**Test vectors:**

| Instrument | Price |
|---|---|
| Up-and-out call | 1.1065 |
| Up-and-out put | 13.282 |
| Asian arithmetic call / put | 5.2243 / 9.2599 |
| Cash-or-nothing ($100) call / put | 41.1161 / 57.8889 (sum = 100e^{−0.01} ✓) |
| Asset-or-nothing call / put | 74.1653 / 75.8347 (sum = S ✓) |
| Floating lookback call / put | 22.52 / 23.15 |
| Best-of call | 17.06 |
| Worst-of put | 23.99 |
| Chooser | 20.89 |

**Spot ladder 100→200:** the barrier call peaks near spot and goes to zero at ≥187.5. Digitals concentrate sensitivity at the strike (pin risk); Asians respond smoothly.

**[digest add] Pitfalls:**
- A daily-monitored MC barrier is not a continuous barrier. Use the Broadie-Glasserman shift B·e^{±0.5826σ√dt}, or a Brownian-bridge hit probability.
- Digital and barrier Greeks blow up near the strike or barrier. Use call-spread replication or smoothing for hedging.
- [**Geometric Asian closed form** — not in book] as a control variate for arithmetic Asians.

**Limitations (book):** constant vol mis-prices Asians; compute cost (1M paths × 365 steps is heavy, so use variance reduction to get similar accuracy at ~100k); jump calibration; hidden gap/knock-out and liquidity risk; capital and regulatory changes.

### Ch 10 – Risk-neutral valuation and finite differences
**Risk-neutral valuation:** V₀ = e^{−rT} E^Q[payoff], with the drift set to r (minus q). Q is a pricing measure, not real-world probability. One MC engine can price many payoffs.

**Test vectors** (S0=100, K=105, r=5%, σ=20%, T=1, N=252, M=10,000, seed 42):
- Binary ($1) call 0.4371, put 0.5141 (sum ≈ e^{−0.05} ✓)
- Up-and-out call (B=110): 0.0253
- Down-and-out put (B=90): 0.5498

**Method selection:**

| Method | Best for | Weakness |
|---|---|---|
| MC | path-dependent / multi-asset | slow convergence, O(1/√N) |
| Trees | early exercise, Bermudan, discrete barriers | blow-up when extra path state is needed |
| FD | 1-D PDE problems, barriers, American | needs grid design, boundary conditions, stability checks |

**FD schemes:**
- Explicit: cheap but only conditionally stable. **[digest add]** Roughly dt ≤ dS²/(σ²S_max²).
- Implicit: unconditionally stable; solves a linear system each step.
- **Crank-Nicolson:** the average of the two; second-order in time and space; tridiagonal system.

**CN coefficients (book code)** for node j (S = j·dS):
- α_j = ¼dt(σ²j² − rj); β_j = −½dt(σ²j² + r); γ_j = ¼dt(σ²j² + rj)
- Solve (I − M)V^{n+1} = (I + M)V^n + boundary terms.
- Boundary conditions: call V(0)=0, V(S_max) = S_max − K e^{−rτ}; put V(0) = K e^{−rτ}, V(S_max) = 0.
- Interpolate the solution at S.
- **Test vector:** S_max=300, K=145, r=5%, σ=20%, T=1, N_S=100, N_T=1000 → at S=150: **C=18.49, P=6.42**.

**[digest add] Pitfalls:**
- The book uses a dense `solve`. Use `scipy.linalg.solve_banded`, which is O(N) per step.
- CN oscillates near the payoff kink. Apply Rannacher smoothing (a few implicit steps at the start), put the strike on a grid node, and use S_max ≈ 3–5× K.
- Handle American exercise with projection or PSOR.

**Limitations:** stability, convergence (refine the grid and check), compute cost, boundary conditions, too few nodes near the strike.

### Ch 11 – Testing and evaluating models
**Metrics:**
- MAE, RMSE, R²
- Sharpe = (R̄ − R_f)/σ
- Sortino = (R̄ − R_f)/σ_downside
- MDD = min_t (V_t − max_{s≤t} V_s)/max_{s≤t} V_s

**Backtest types:** event-driven (realistic), vectorised (fast), Monte Carlo (randomised), walk-forward (rolling train → test). A full backtest needs positions, P&L, costs, slippage and execution assumptions.

**Validation tools:** out-of-sample, walk-forward, time-series cross-validation (no look-ahead; train always before test), bootstrap, sensitivity analysis.
- **Key lesson:** a single split gave R²=0.73, but 5-fold CV gave a mean of 0.05. **One split misleads.**

**Overfitting controls:** Lasso (α=0.1), Ridge (α=0.5), RF (100 trees, R² 0.65), learning curves, ensembles, drift monitoring, paper trading, regime-based backtests (bull/bear/volatile), regular reviews.

**Option-model validation sequence:** calibration → out-of-sample → error metrics → scenario analysis → sensitivity analysis → Greek testing → stress table → spot × vol matrix.
- Calibration: minimise Σ(model − market)² over σ with scipy `minimize`. Strikes 90–110 gave σ=12.57%.
- In-sample: MAE 1.2258, RMSE 1.5342, R² 0.7058. Out-of-sample (strikes 85–105): MAE 2.637, RMSE 3.4955.

**Test vectors** (ATM S=K=100, T=1, r=5%, σ=20%):
- C=10.45, Δ=0.6368, Γ=0.0188, θ=−6.414/yr, vega=37.524, ρ=53.23
- Scenario (120, 100, 0.5y, 3%, 25%) → 22.76; (80, 90, 2y, 7%, 30%) → 14.19
- Spot × vol matrix (spot 80–120 × vol 15–35%): (100, 20%)=10.45; (80, 15%)=0.80; (120, 35%)=30.51

**Stress table:** spot ±20%, vol 20→30%, r +2%, T → 3 months. Report Δprice and ΔGreeks against the base. Short-dated: Γ up, vega down, θ more negative.

The unit conventions for θ, vega and ρ must be stated explicitly everywhere.

### Ch 12 – Strategies, portfolio optimisation, risk
- In an options book, diversification means spreading across payoff shapes, strikes, maturities, IV exposures and Greeks, not just across underlyings.
- **Mean-variance:**
  - μ_p = wᵀμ; σ_p = √(wᵀΣw)
  - Max Sharpe via SLSQP, with Σw = 1 and bounds [0,1]
  - Example: μ=[0.08, 0.12], Σ=[[0.04,0.02],[0.02,0.09]] → w ≈ [0.599, 0.401]
- **Pitfalls in the book:**
  - Its "independent" σ_p ignores covariance.
  - Its Sharpe omits the risk-free rate.
  - A 3-asset optimisation produced a corner solution [0,0,1].
  - **[digest add]** MPT's normality assumption is poor for option returns, which are skewed and bounded. Prefer scenario / CVaR optimisation and Greek-budget constraints.
- **Efficient frontier:** 10k random weight draws.
- **Payoff code templates** (net of premium): protective put (K=95, premium 3), covered call (K=110, 5), collar (put 95 / call 110), iron condor (95/100/105/110), straddle (K=100, 12), strangle (95/105), bull call (100/105), bear put (105/100), butterfly (95/100/105).

**Payoffs [digest add]**, with Π = net premium:
- Straddle: |S_T−K| − Π; breakevens K ± Π
- Strangle: max(K_p − S_T, 0) + max(S_T − K_c, 0) − Π
- Bull call spread: max(S_T−K1,0) − max(S_T−K2,0) − Π; maximum profit (K2−K1) − Π
- Butterfly: max(S−K1,0) − 2max(S−K2,0) + max(S−K3,0) − Π
- Covered call: S_T − S_0 + c − max(S_T−K,0)
- Collar: stock + long put − short call

**Risk integration:** pre-trade loss limits, diversification, stop-loss / take-profit, adaptive monitoring.
- Parametric VaR = z_α σ_p √h·V (95% → z = 1.645): −0.27.
- MC VaR (10k sims, 3 assets): −0.26. Also report CVaR.

**[digest add] Portfolio Greeks aggregation** (only implied in the book):
- Δ_port = Σ_i n_i · m_i · Δ_i (n = contracts, m = multiplier); the same for Γ, vega, θ.
- Express in dollars: $Δ = Δ·S; $Γ(1%) = ½Γ·S²·0.01²; vega per vol point.
- Aggregate per underlying, then beta-weight to an index for book-level risk.
- Hedge in sequence: neutralise gamma/vega with options first (since they carry delta), then delta with the underlying or futures.

### Ch 13 – Cross-asset valuation
**Toolkit:** `bsm_dividend` (+delta), `garman_kohlhagen`, `black76` (+delta), `caplet_black`.

**Models:**
- **Garman-Kohlhagen (FX):** BSM with q → r_f and r → r_d
  - C = S e^{−r_f T} N(d1) − K e^{−r_d T} N(d2)
  - d1 = [ln(S/K) + (r_d − r_f + σ²/2)T]/(σ√T)
- **Black-76 (futures):** C = e^{−rT}[F N(d1) − K N(d2)]; P = e^{−rT}[K N(−d2) − F N(−d1)]
  - d1 = [ln(F/K) + σ²T/2]/(σ√T)
  - Δ_F = e^{−rT} N(d1)
  - Storage, convenience yield and carry are already embedded in F.
- **Black caplet:** N · τ · DF · [F N(d1) − K N(d2)], with d1 = [ln(F/K) + σ²T/2]/(σ√T), F the forward rate, τ the accrual fraction.

**Test vectors:**

| Instrument | Inputs | Result |
|---|---|---|
| AAPL call | S=175.16, K=180, T=0.5, r=5%, q=0.55%, σ=24% | 11.41, Δ 0.52 |
| EUR/USD call | S=1.08, K=1.10, T=0.25, r_d=5.25%, r_f=3%, σ=9.5% | 0.0143 USD per EUR |
| WTI futures call | F=78, K=80, T=0.5, r=5%, σ=30% | 5.58, Δ_F 0.48 |
| SOFR caplet | N=10mm, τ=0.25, F=4.35%, K=4%, T=0.5, DF=0.975, σ=22% | 11,468.08 |

**Cross-asset comparison:**
- Raw prices aren't comparable (different units, notional and accrual), so compare **normalised % sensitivities**.
- Market-appropriate bumps: equity +5%, FX +2%, futures +5%, rates +25bp; vol +2 points absolute.
- FX shows the highest % sensitivity because its premium is so small.

**Hedge instruments must match the exposure:** stock or index for equity, currency for FX, futures for commodities, FRA / swap / forward-rate for rates.
- **[digest add]** FX vols are quoted by delta (ATM, 25Δ risk reversals and butterflies). Use the market's delta convention: premium-adjusted, spot vs forward.

**Workflow:** define the contract and its conventions → pick the model that matches the product → compute sensitivities and stresses → interpret them against the hedges actually available.

### Ch 14 – Machine learning case studies
**Data:**
- Use **one cross-sectional snapshot** (2025-12-30). Never mix dates without adding state variables.
- HV30/HV60 from log returns × √252 (0.141 / 0.178).
- Treasury pillars → years, linearly interpolated to each option's maturity.

**Filters:** T > 0.02y, K > 0, bid/ask present, mid > 0, 0.01 < IV < 5, ask ≥ bid. 2,172 rows remain (1,737 train / 435 test).

**Features:** type flag, log-moneyness ln(S/K), T, √T, r, IV, HV30, HV60, intrinsic value.
- Time value (mid − intrinsic) and the BS benchmark price are **excluded from the inputs** to avoid leakage; they are used only for comparison.

**Models:** mean baseline, BS benchmark (from observed IV), LinearRegression (StandardScaler pipeline), RF (300 trees, max_depth 10), GBR (300 trees, lr 0.05, depth 3); 80/20 split, random_state 42.

**Price results:**

| Model | RMSE | R² |
|---|---|---|
| GBR | 2.00 | 0.999 |
| RF | 2.98 | |
| BS benchmark | 4.97 | |
| Linear | 6.43 | |
| Baseline | 63.4 | |

- RF feature importance: intrinsic value 0.98. Payoff structure explains almost everything.
- Residuals widen at high prices.
- Caveat: listed options are American while the BS benchmark is European.

**IV-surface results:**

| Model | RMSE | R² |
|---|---|---|
| RF | 0.0775 | 0.973 |
| GBR | 0.097 | 0.958 |
| Linear | 0.313 | 0.567 |
| Baseline | 0.475 | |

- Importance: log-moneyness 0.66, r 0.11, √T 0.10, T 0.09.
- Errors are larger in the sparse high-IV wings.

**RL dynamic hedge:**
- Setup: short AAPL 2026-02-20 C275, S=273.08, 52 daily steps, r=3.686%, IV 23.36%, premium 8.75, transaction cost 5bp per $ traded, μ=0, GBM paths.
- `HedgingEnv` (gymnasium): state = [S/S0, moneyness, τ/T, BS Δ, current hedge, last return]; action = hedge ratio ∈ [0,1]; reward penalises P&L variance and costs; trained with PPO (stable-baselines3).
- The benchmark is a discrete BS delta hedge with a cash account, rebalanced each step, costs charged on every trade, and liquidation at expiry.
- **Terminal P&L std:**

| Strategy | Std | 1% tail | Worst |
|---|---|---|---|
| Unhedged | 13.58 | −47.5 | −71.9 |
| **BS delta** | **1.20** | −3.82 | |
| RL | 6.70 | −18.95 | |

- RL beats unhedged but loses to delta hedging, because the world is model-consistent. **[digest add]** RL / deep hedging only earns its place under frictions, jumps, stochastic vol or risk-measure objectives (CVaR), as in Bühler et al.

**RL allocation:**
- Assets: stock, a synthetic defensive asset, cash. Regime switching with p_stay 0.94 / 0.88. Weights from a capped softmax (≤70% per asset). Reward = excess return − risk − turnover.
- Result: RL mean 100.64 (std 3.04) vs 100% stock 100.90 (std 9.85) vs equal weight 102.35 (std 4.19).
- The learned policy was nearly static. Adaptive behaviour needs richer state and reward design.

**Limitations:** single snapshot (approximation, not forecasting); non-institutional data; American-vs-European benchmark mismatch; fit isn't usefulness (stability, interpretability, control); GBR is slower because it builds trees sequentially.

### Ch 15 – Best practices and future trends
- **Recap:** BSM plus extensions (stochastic vol, jumps); volatility forecasting (HV, GARCH); dynamic delta hedging; Greeks monitoring; Python stack NumPy / pandas / SciPy / **QuantLib**.
- **Backtesting:** guard against overfitting, poor data and look-ahead bias (López de Prado). Use vectorised tests for screening and event-driven tests for realism.
- The book's delta-hedge demo (fixed Δ = 0.5 against stock returns, ending at 0.595 cumulative) is purely illustrative. Real hedging needs option revaluation, rebalancing frequency, costs and time-varying Δ.
- **Technology:** algorithmic trading (overfitting, coding/connectivity failures, kill switches); HFT (latency, colocation, automated risk controls); cloud for MC; DeFi / smart contracts (regulation, contract bugs, fragmented liquidity); DEXs; ESG options; quantum computing (pricing speed-ups, crypto risk).
- **ML/AI:** predictive analytics; feed-forward NN pricer (inputs S, σ, T; dense 64-32 ReLU; Adam, MSE, 100 epochs, batch 10, 20% validation); LSTM vol forecaster (10-step windows, 50 units, 50 epochs, batch 20). Risks: overfitting, privacy, fairness, black-box explainability.
- **Alternative data:** sentiment / NLP, geospatial, IoT. Validate source credibility, cleaning, consistency across sources, and timeliness.

---

## 3. Components an options module in a hedge-fund system should have

Interfaces are sketches in Python style. Everything is pure-functional where possible, unit-explicit, and vectorised.

**1. `MarketDataSnapshot` (immutable, versioned, as-of timestamp)**
- `spot(ul)`, `forward(ul, T)`, `futures(ul, expiry)`, `discount_curve(ccy).df(T)/zero(T)`, `div_yield(ul)` or `div_schedule(ul)`, `borrow(ul)`, `vol_surface(ul)`, `chain(ul)`.
- Persisted as Parquet/CSV snapshots for reproducibility and regression tests (Ch 1, 3).

**2. `OptionChainCleaner`**
- `clean(chain, asof, rules) -> CleanChain`
- Rules: mid price; ask ≥ bid; mid > 0; minimum T; IV bounds; staleness by last-trade age; strike band; OTM selection.
- Outputs missing-data flags; winsorises; logs dropped rows with reasons.

**3. `Instrument` / contract model**
- Dataclasses: `VanillaOption(ul, K, expiry, cp, style={EU, AM, BERM}, settlement, multiplier, exercise_dates)`, `FuturesOption`, `FXOption(ccy_pair, premium_ccy, delta_convention)`, `Caplet(notional, accrual, fixing, pay)`, plus `Barrier`, `Asian`, `Digital`, `Lookback`, `Rainbow`, `Chooser`.
- An exercise-style default table by market (Ch 2).

**4. `PricingEngine` protocol**
- `price(inst, mkt, model) -> PriceResult(value, std_err=None, diagnostics)`
- Analytical: `BSM` (with q), `Black76`, `GarmanKohlhagen`, `BlackCaplet`, digitals, barriers (Reiner-Rubinstein), geometric Asian.
- `Lattice(CRR | LeisenReimer | Trinomial, n_steps default ≈ 252/yr, american=True)`, with a probability guard.
- `MonteCarlo(paths=50k–100k, steps, seed, antithetic=True, control_variate=..., qmc='sobol', martingale_correct=True)`, returning a standard error and CI. LSM for American with separate regression and pricing paths.
- `PDE(CrankNicolson, NS, NT, Smax=4K, rannacher=2, solver=banded, american=PSOR)`.
- Model registry plus a routing rule: closed form if it exists → PDE for 1-D early exercise or barriers → trees → MC for path-dependent or multi-asset.

**5. `ImpliedVolSolver`**
- `iv(price, inst, mkt) -> (sigma, status)`: arbitrage-bound check → Newton (Brenner-Subrahmanyam seed) → Brent fallback on [1e-6, 5]; tolerance 1e-8; status codes such as BELOW_INTRINSIC, NO_CONVERGE, LOW_VEGA. Vectorised across the chain.

**6. `VolSurface`**
- `fit(clean_chain, method={'svi', 'sabr', 'spline', 'ml'})`, `vol(K, T)`, `total_var(k, T)`, `local_vol(K, T)`.
- Arbitrage checks: butterfly (∂²C/∂K² ≥ 0) and calendar (total variance non-decreasing in T).
- Parameter-stability tracking across days. Sticky-strike vs sticky-delta setting for scenarios.

**7. `VolForecaster` (time series)**
- `GARCH(1,1)/EGARCH/GJR` via `arch`: `fit(returns_pct)`, `forecast(h) -> annualised σ` (handles the ÷100 and √252 explicitly). Rolling HV (30/60/252).
- Feeds the realised-vs-implied signals and risk; not used for marking.

**8. `Greeks` service**
- `greeks(inst, mkt, model, method={'analytic', 'bump'}, bumps={S: 1% relative or 0.01, vol: 1 point, r: 1bp, t: 1 day}) -> GreekVector`.
- First order plus vanna, volga, charm, speed, zomma, color.
- **Explicit unit metadata:** per-1.00 vs scaled; theta per calendar or trading day.
- Analytic-vs-bump reconciliation test.

**9. `Portfolio` / `RiskAggregator`**
- `positions -> exposures`: Σ n·mult·Greek per underlying; $Δ, $Γ, vega per point, θ per day.
- Beta-weighted book delta. Bucketed vega by tenor and strike.
- Limits checks: Greek budgets, notional, concentration, margin.

**10. `ScenarioEngine`**
- `revalue(portfolio, shocks)` with **full revaluation**, not a Greek approximation, for large moves.
- Standard sets: spot ±5/±20%, vol ±5 points and ×1.5, rates ±50bp/+2%, time −1d/−30d, joint spot × vol grids, historical crash replays.
- `pnl_explain()`: Greek-based P&L attribution (Δ, ½Γ, vega, θ, residual).

**11. `VaR/ES` module**
- Historical simulation (the bank default), parametric (z·σ), and MC full revaluation (~5k–10k scenarios). Always report ES/CVaR alongside VaR; backtest VaR exceptions.

**12. `HedgingEngine`**
- `target_hedge(portfolio, policy={'delta', 'delta_gamma', 'delta_vega'}, instruments)`, rebalance triggers (time, delta band, gamma-scaled bands), cost model (bps per $, spread), discrete hedge simulator for backtests (cash account, costs, terminal P&L distribution).
- An RL policy is allowed only if it beats the BS-delta baseline out of sample.

**13. `StrategyBuilder`**
- Leg composition (vertical, straddle, strangle, condor, butterfly, calendar, collar, covered call), with payoff/P&L at expiry and before expiry (BSM revaluation), breakevens, max profit/loss, and aggregate Greeks. MC P&L distributions for multi-leg structures.

**14. `ValidationHarness`**
- Golden test vectors (Sections 2.4–2.13), put-call parity, cross-model convergence (BS vs tree vs PDE vs MC within tolerance), boundary and limit tests (deep ITM/OTM, T → 0, σ → 0), monotonicity and convexity, calibration out-of-sample MAE/RMSE, walk-forward / time-series CV for ML, timing benchmarks.

**15. `MLSurrogates` (optional)**
- `train(snapshot_features, target={'price', 'iv'})` with time-ordered splits, leakage guards, baseline + BS benchmark comparison, feature importance, residual diagnostics, and a no-arbitrage post-check before use.

---

## 4. Top 12 principles

1. **Separate data, pricing and risk layers.** Keep market data as immutable, versioned snapshots so every number can be reproduced.
2. **Clean before you price.** Use mid prices; filter stale and illiquid quotes; ask ≥ bid; keep NaN (missing ≠ zero); winsorise and flag rather than silently imputing; match the discount rate to maturity; model dividends and carry explicitly.
3. **Make conventions explicit and unit-tagged:** theta per day or per year, vega per point or per 1.00, rho per bp or per 1%, multipliers, day counts, FX delta conventions, futures vs spot underlyings. Most "model bugs" are really convention bugs.
4. **Match the model to the product feature.** Closed form when one exists; trees or PDE for early exercise; MC for path-dependent or multi-asset payoffs; Black-76 for futures; Garman-Kohlhagen for FX; Black for caplets. Don't use spot BSM for commodities, negative prices or long-dated stochastic-vol products.
5. **Cross-validate every numerical engine against BSM** (and against each other) and check that the error shrinks as n, paths or the grid grow. Watch tree oscillation, discrete-barrier bias, CN kinks and the LSM low bias.
6. **Every MC price carries a standard error.** Fix seeds for tests, use variance reduction (antithetic, control variates, quasi-MC) by default, and martingale-correct any non-Gaussian shocks.
7. **Implied vol is solved, never assumed.** Check bounds first, use a robust Newton-to-Brent fallback, solve OTM quotes, and return status codes. Choosing the vol input dominates pricing error.
8. **Know which volatility question you are answering.** The surface (SABR / SVI / local vol / ML) is for marking; GARCH and HV are for forecasting and risk; Heston and jumps are for dynamics. Calibrations must be arbitrage-free, stable and validated out of sample.
9. **Greeks are local and dynamic.** Recompute them continuously; add second-order Greeks (vanna, volga, charm) for vol books; use full revaluation for large moves and jumps; run spot × vol × time grids, not single-factor shocks.
10. **Aggregate risk at book level in dollar terms** (Σ n·mult·Greek, beta-weighted). Hedge gamma and vega with options first, then delta with the underlying or futures. Include transaction costs and discrete rebalancing when judging hedges.
11. **Test like a validator:** golden vectors, parity, boundary and limit tests, stress tables, calibration out of sample, time-ordered cross-validation (a single split misleads), walk-forward backtests of both pricing and hedging. Rounding is for display only.
12. **ML and RL must beat strong classical baselines** (the BS benchmark, the BS delta hedge) on leakage-free, time-ordered tests, and remain interpretable and arbitrage-consistent. Otherwise don't deploy them. Performance (latency, timing) is part of model design, because pricers are called millions of times.

