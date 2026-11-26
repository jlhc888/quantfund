# SPEC-14 — Options v2: forwards, surfaces, stochastic-vol pricing

> **Status:** implemented in Phase 7 (`options/forward.py`, `surface.py`, `cf.py`, `variance.py`,
> `greeks_harness.py`, `montecarlo.heston_mc`, `features/options.py`). **Exit criterion met:** the SSVI surface fitted
> to a Heston chain passes the static-arbitrage report on a 61 × 40 grid (calendar and butterfly).
> **Amendments made during implementation:**
> - **SSVI with a global ρ** (the special case of eSSVI). Its no-arbitrage conditions hold *by construction* through
>   the parametrisation: θ_T as cumulative positive increments, η ∈ (0, 2/(1+|ρ|)), γ ∈ (0.01, ½). The fit's IV
>   RMSE on a Heston chain is about 0.4 vol points.
> - **COS defaults are N = 1024, L = 24, with the range shifted per strike.** With the textbook N = 256, L = 10
>   and a fixed range, deep-ITM/OTM strikes and short-dated jumps missed Lewis by up to 6e-3; now within 1e-6.
> - **Heston CF in a cancellation-free form**: b − d = −ξ²(iu + u²)/(b + d), plus an accurate complex log(1+z)
>   (NumPy's complex `log1p` lost precision); this is what makes the ξ → 0 limit match BSM within 1e-6.
> - **Calibration objective** is the IV residual linearised as price error / market vega (no root-finding per
>   evaluation). **The Feller penalty is off by default**: a Heston chain with ξ² > 2κθ (typical of equities) was
>   fitted 7% off in ξ and 6% in ρ with the penalty on; without it every parameter is recovered within 1%.
> - **Quote cleaning** keeps a baseline: wide deep-OTM quotes fail sanity even on a clean chain (1-cent minimum
>   spread > ½ mid); planted outliers are removed with no false positives beyond that baseline.
> - **Greeks harness:** BSM and the CF engine match finite differences for all 11 Greeks; CRR and MC for the first-
>   order Greeks they resolve. The SPEC-07 errata (charm, color) are closed by this harness.

**Extends SPEC-07.**
**Sources:**
- quantflow: `options/parity.py` (parity-implied forward), SVI/eSSVI, Heston/Bates/double-Heston characteristic functions, Lewis/COS/Carr-Madan pricers, calibration.
- quant-trading: `VIX Calculator.py` (CBOE model-free variance).
- options-premium-selling-dashboard: forward VRP from a pooled ridge realised-vol forecast. Its 79% win-rate claim is rejected.
- Options-Pricing-with-Python repo code: confirms our errata.
- Learn-Quant: a Dupire implementation that is wrong. It serves as a negative test.

## First principles
1. **Carry is unknown; parity is not.** For European options `C − P = DF·(F − K)` holds with no assumption about dividends or borrow. Regressing C − P on K across near-ATM strikes recovers F and DF from prices alone. That removes the biggest source of call/put IV disagreement on single stocks.
2. **Quote in forward space, OTM only.** ITM prices carry almost no time value, so their IVs are numerically unidentifiable.
3. **A surface must be arbitrage-free before it is used**: no calendar or butterfly arbitrage. Otherwise local vol, Greeks and risk all inherit nonsense.
4. **Flat-vol BSM cannot price the smile.** Anything smile- or path-dependent needs a stochastic-vol model calibrated to the surface.

## 14.1 Parity-implied forward (`options/forward.py`)
```python
def implied_forward(chain: pd.DataFrame, T: float, n_strikes: int = 8) -> tuple[float, float]
    # chain cols: strike, call_bid, call_ask, put_bid, put_ask. WLS of (C_mid - P_mid) on K,
    # weights = 1 / (parity half-spread)^2 over the n strikes nearest |C-P| min → (F, DF)
def implied_vol_fwd(price, F, K, T, DF, kind) -> float        # Black-76, reuses SPEC-07 solver
```
* **AC-14.1.1** On a synthetic chain generated with known (F, DF) plus bid/ask noise, F is within 1 bp and DF within 1e-4.
* **AC-14.1.2** On a noise-free chain, call and put IVs at the same strike agree within 1e-8 once computed in forward space.

## 14.2 Vol surface (`options/surface.py`)
```python
def svi_slice(k: np.ndarray, w: np.ndarray, weights=None) -> SVIParams        # raw SVI; total variance w = σ²T
def essvi_surface(slices: dict[float, pd.DataFrame]) -> ESSVISurface        # θ_t, ρ, φ(θ) with no-arb constraints
def static_arbitrage_report(surface, k_grid, T_grid) -> dict                # calendar: ∂w/∂T ≥ 0; butterfly: g(k) ≥ 0
def clean_chain(chain) -> pd.DataFrame   # two-pass outlier filter: quote sanity (bid>0, spread<x%), then residual vs first fit
```
* **AC-14.2.1** The fitted surface on a synthetic Heston chain passes the static-arbitrage report everywhere on the grid.
* **AC-14.2.2** Planted outlier quotes are removed and the fit RMSE improves.
* **AC-14.2.3** Durrleman's g(k) ≥ 0 at every fitted slice.

## 14.3 Characteristic-function pricing & models (`options/cf.py`)
```python
class CFModel(Protocol):
    def cf(self, u: np.ndarray, T: float) -> np.ndarray      # E[exp(iu·ln(S_T/F))]
class Heston(CFModel):  v0, kappa, theta, xi, rho            # Albrecher "little trap" formulation
class Bates(Heston):    lam, mu_j, sigma_j
class Merton(CFModel):  sigma, lam, mu_j, sigma_j
def price_lewis(model, F, K, T, DF, kind) -> float
def price_cos(model, F, K, T, DF, kind, N=256, L=10) -> float
def calibrate(model_cls, surface_quotes, weights, feller_penalty=1e3, x0=None) -> CalibrationResult
    # objective on IV residuals (not prices); two stages: global (differential evolution, seeded) -> local (L-BFGS-B)
```
* **AC-14.3.1** Heston with ξ → 0 reproduces BSM at σ = √θ = √v0 within 1e-6.
* **AC-14.3.2** Lewis and COS agree within 1e-6 across the grid.
* **AC-14.3.3** Merton with λ = 0 equals BSM.
* **AC-14.3.4** Calibrating to a chain generated from known Heston parameters recovers them within 5% (κ within 20%; it is weakly identified).
* **AC-14.3.5** Monte Carlo with full-truncation Euler agrees with the CF price within 3 SE.

## 14.4 Model-free implied variance and VRP feature (`options/variance.py`, `features/options.py`)
- **CBOE method:**
  1. Find the forward F from parity at the strike with minimum |C − P|.
  2. Set K₀ = the first strike ≤ F.
  3. Build an OTM strip, cut off after two consecutive zero bids.
  4. Compute σ² = (2/T)·Σ(ΔK/K²)·e^{rT}·Q(K) − (1/T)(F/K₀ − 1)².
  5. Interpolate to 30 days.
- **Forward VRP feature:** `IV²(30d) − E_t[RV²(30d)]`, where the RV forecast is a **pooled ridge HAR** fitted walk-forward (SPEC-11 §11.8 harness).
  - Used as a signal and state variable for equity strategies.
  - Its long/short-vol use must pass G1–G4. Win rate is *never* the evidence; see SPEC-11 §11.9 on baseline-adjusted hit rate.
* **AC-14.4.1** On a chain priced from flat σ, the model-free variance equals σ² within 1%.
* **AC-14.4.2** The VRP feature passes FEAT-CAUSAL.

## 14.5 Greeks convention harness
A single table of conventions:
- theta, charm and color per calendar year, as d/dt = −d/dT;
- vega per 1.00;
- rho per 1.00.

The harness checks every Greek (BSM, CRR, MC, CF) against central finite differences in that convention. The SPEC-07 errata are recorded here as closed: the book repo's current code reproduces our values.
* **AC-14.5.1** Every Greek of every engine matches its finite difference within tolerance, all in the stated convention.

## 14.6 Not adopted
- **Learn-Quant's Dupire local vol:** it returns about 1% local vol on a flat 20% surface. Local vol is deferred until §14.2 exists, and is then tested against flat and Heston surfaces.
- **ML option pricers that use implied vol as an input feature** (book ch14): the target leaks in.
- **Short-premium "edge scores" judged by win rate.**
