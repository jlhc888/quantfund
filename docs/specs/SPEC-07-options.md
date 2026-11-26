# SPEC-07 — Options pricing & risk (`quantfund.options`)

Source: *Options Pricing with Python* (formulas verified against book code; see `research/digests/options.md`). Units are stated explicitly everywhere: theta **per year** (÷365 per calendar day), vega **per 1.00 vol** (÷100 per vol point), rho **per 1.00 rate** (÷100 per 1%).

## 07.1 Black-Scholes-Merton (`options.bsm`)
`d1 = [ln(S/K) + (r − q + σ²/2)T]/(σ√T)`, `d2 = d1 − σ√T`.
Call `S e^{−qT}N(d1) − K e^{−rT}N(d2)`; Put `K e^{−rT}N(−d2) − S e^{−qT}N(−d1)`. Inputs validated (S, K, σ, T > 0). Vectorised over NumPy arrays.
Greeks: delta, gamma, vega, theta, rho (closed forms per digest Ch4) and second-order vanna, volga, charm, speed, zomma, color (Ch8).
* **AC-07.1.1** S=273, K=250, T=1, r=.035, σ=.28 ⇒ C=47.134, P=15.535; put-call parity residual < 1e-10.
  *Erratum:* the book (ch4) prints C=45.04 / P=7.97 for these inputs; those values violate put-call parity (C−P = 37.07 vs S−Ke^{−rT} = 31.60), so textbook BSM is used.
* **AC-07.1.2** S=100, K=105, T=1, r=.05, q=.01, σ=.20 ⇒ C=7.491693, P=8.365799, Δc=0.517151, Γ=0.019718, vega=39.435, θc=−5.6375/yr, ρc=44.22, vanna=0.2838, volga=−1.5909 (book test vector).
  *Errata (verified by finite differences):* charm is ∂Δ/∂t = −∂Δ/∂T → call −0.102083, put −0.111983 (the book prints −0.112426 / −0.102525, a sign error on the dividend term). Color is reported as ∂Γ/∂t = −∂Γ/∂T (+0.010357), consistent with theta and charm; the book prints the ∂Γ/∂T sign.
* **AC-07.1.3** Analytic Greeks match central finite differences (dS=0.01, dσ=1e-4, dT=1e-5) within 1e-3 relative.

## 07.2 Implied volatility (`options.iv.implied_vol`)
1. Check no-arbitrage bounds: call ∈ [max(Se^{−qT} − Ke^{−rT}, 0), Se^{−qT}]; outside ⇒ NaN.
2. Newton from Brenner-Subrahmanyam seed `σ₀ = sqrt(2π/T)·P/S`, step `σ −= (BS − P)/vega`; fall back to Brent on [1e-6, 5] when vega < 1e-8 or iterate leaves bounds. Tolerance 1e-10 price, max 100 iterations.
* **AC-07.2.1** Round-trip σ∈{0.05, 0.2, 0.8} at moneyness 0.8/1/1.2 recovered to 1e-6 for **OTM/ATM** options (deep-ITM time value is numerically unidentifiable — solve OTM only). S=K=100, T=.5, r=.03, σ=.2 ⇒ C≈6.37 → IV 0.2000.

## 07.3 Trees (`options.trees`)
CRR: `u = e^{σ√dt}`, `d = 1/u`, `p = (e^{(r−q)dt} − d)/(u − d)`; American via `max(intrinsic, continuation)` at each node. Default steps = 252·T (min 50). Vectorised backward induction. Guard `0 < p < 1`.
* **AC-07.3.1** S=100, K=105, T=1, r=.05, σ=.2: binomial n=1000 European call within 0.005 of BS 8.0214; American put ≈ 8.74 (±0.02) > European 7.90.

## 07.4 Monte Carlo (`options.montecarlo`)
Exact GBM step `S_{t+dt} = S_t·exp[(r − q − σ²/2)dt + σ√dt Z]`; antithetic variates; optional control variate (BS price of vanilla); returns `(price, stderr)`. Payoffs: european call/put, arithmetic Asian, up/down-and-out barriers (discrete monitoring with Broadie-Glasserman shift `B·e^{±0.5826σ√dt}` when `continuity_correction=True`).
* **AC-07.4.1** European MC within 3 stderr of BS. **AC-07.4.2** Antithetic stderr < plain stderr for same path count.

## 07.5 Option book (`options.book.OptionBook`)
Positions `(underlying, type, K, T, qty, multiplier)`; `greeks(spot, vol, r, q)` aggregated in currency units (dollar delta = Δ·S·qty·mult; dollar gamma per 1% = ½Γ S²·0.01²·qty·mult·100; vega per vol point); `scenario_grid(spot_shocks, vol_shocks)` full revaluation P&L; `delta_hedge_shares`.
* **AC-07.5.1** Long call + short same call ⇒ all aggregated Greeks 0. Long 10 calls at Δ .6, mult 100 ⇒ hedge −600 shares.
