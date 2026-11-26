# SPEC-10 — Cross-sectional factor risk model & neutralisation gate

> **Status:** implemented in Phase 4 (`risk/factor_model.py`, `research/attribution.py`, CLI `risk`, `g2b`).
> **Findings and amendments:**
> - **Knockout (AC-10.6) passes decisively** once defect D8 was fixed: min-variance with shorts on 120 names, realised
>   vol 49 bps/day (factor) vs 78 (126-day sample) vs 55 (Ledoit-Wolf); long-only 65 vs 68 vs 67.
> - **Newey-West applies to specific risk too** (Barra USE4 does the same). Without it, multi-day risk is under-forecast
>   wherever residuals are autocorrelated.
> - **Bias statistic is horizon-specific.** The synthetic generator's open-to-open returns are MA(1) by construction
>   (each open shares the next close's shock). NW correctly adds that to multi-day risk, so AC-10.5 is tested as
>   daily bias with NW off (0.97) and 5-day bias with NW on (1.01).
> - **AC-10.2** holds exactly for the regression's own y (Huber off). With Huber on, the fit uses clipped y and
>   residuals are taken from raw y by design, so they are not orthogonal for the clipped observations.
> - **Factor returns are dated by exposure date t** and are known at the open of t+2; `risk_model(asof)` uses only
>   dates ≤ asof − 2 sessions.
> - **G2b clause clarified:** "residual IC ≥ 50% of raw IC" counts only when raw IC t_HAC ≥ 2 (otherwise 0 ≥ 0.5·0 passes).
> - **G2b exposure bounds presuppose in-solver factor bands** (SPEC-12 §12.4). A small quantile book (8 names a leg)
>   has ≈0.18σ of pure noise per style, so it fails the bounds whatever its edge. Momentum (intended factor declared)
>   passes residual IC (t 3.4), alpha (t 2.9) and placebo (Sharpe 1.54 vs 95th pct 0.83) but fails exposures (23%).

**New L5 module `risk/factor_model.py` + research module `research/attribution.py`.** Requires SPEC-09 §09.3 (reference data: sector, shares outstanding).
**Sources:** toraniko-alpha101 (`model.py`, `styles.py`, `math.py`: joint WLS with sector sum-to-zero), Quantopian risk template (sector + styles, `RiskModelExposure`, `DollarNeutral`), ML4T `factor_attribution.py` (HAC regressions, placebo benchmark). Fixes toraniko flaws: two-step estimation, residuals taken from clipped returns, no covariance layer, today's GICS used for history, a muddled momentum definition.

## First principles
1. **Estimation error.** A sample covariance of N assets has N(N+1)/2 parameters. With N=200 and T=500 most of them are noise, and an optimiser amplifies exactly that noise. A factor model `Σ = B F Bᵀ + D` has K(K+1)/2 + N parameters (K ≈ 15–20), so it is far better conditioned.
2. **Edge vs. exposure.** A cross-sectional "alpha" that is really size, momentum or beta is a known risk premium: cheaply replicable, crowded, and lost in factor drawdowns. Incremental value is the part that survives neutralisation.
3. **Honest timing.** Exposures use data ≤ t. Factor returns are estimated on the **same next-open return convention** the backtester trades (C3), so model and P&L agree.

## 10.1 Exposures B_t (N × K), all point-in-time
| factor | definition (data ≤ t) |
|---|---|
| market | 1 for every name |
| sector_j | dummy from the C1b classification valid at t (sectors with fewer than 10 names are merged) |
| size | log(market cap) |
| momentum | Σ log returns over t−252…t−21 (consistent with `features.momentum`) |
| reversal | −(21-day return) |
| volatility | 63-day EWMA volatility of daily returns |
| liquidity | log(63-day median dollar volume) |
| beta | 252-day beta to the cap-weighted universe return, shifted |
| value, quality (optional) | from SPEC-09 fundamentals when available; otherwise omitted, and the gap is documented |

**Style standardisation:**
1. Winsorise at the 1st/99th percentile.
2. Standardise with the **cap-weighted mean** and the **equal-weighted std**, so the cap-weighted market has zero style exposure.
3. Optionally orthogonalise volatility and beta to size, if their VIF exceeds 5.

## 10.2 Factor returns (daily joint WLS)
For each date t, regress the next-open return `r_{t+1→t+2}` on `B_t` with weights `w_i = sqrt(mcap_i)`, or `1/σ²_spec,i` once specific risk exists. The sector **sum-to-zero** constraint (cap-weighted sector returns sum to 0) is imposed by a change of variables `f_sector = R·g`, as in toraniko. Estimation:
- solve on Huber-clipped or winsorised returns, for robustness;
- compute residuals `ε = r − B f` from **raw** returns (fix of toraniko).

```python
@dataclass(frozen=True)
class FactorModelConfig:
    styles: tuple[str, ...] = ("size", "momentum", "reversal", "volatility", "liquidity", "beta")
    weight: Literal["sqrt_mcap", "inv_spec_var"] = "sqrt_mcap"
    winsor: float = 0.01
    huber_c: float = 1.345
    hl_vol: int = 90; hl_corr: int = 480; nw_lags: int = 2
    min_sector_names: int = 10
def style_exposures(panel: Panel, ref: ReferenceData, asof, cfg) -> pd.DataFrame
def estimate_factor_returns(panel, ref, cfg) -> tuple[pd.DataFrame, pd.DataFrame]   # f[date × K], eps[date × N]
```

## 10.3 Covariance & specific risk
- **Factor covariance F:** EWMA with half-life `hl_vol` for volatilities and `hl_corr` for correlations, plus a Newey-West adjustment with `nw_lags`. Eigenfactor adjustment is a later option.
- **Specific risk D:** EWMA of ε², shrunk (Bayesian) toward the mean of the name's size decile, with a floor at the 5th percentile.
```python
@dataclass
class RiskModel:
    B: pd.DataFrame; F: pd.DataFrame; D: pd.Series; asof: pd.Timestamp
    def cov(self) -> pd.DataFrame                     # B F Bᵀ + diag(D)
    def exposures(self, w: pd.Series) -> pd.Series    # Bᵀ w
    def risk_decomp(self, w: pd.Series) -> dict       # factor vs specific variance; per-factor contribution
def build_risk_model(panel, ref, asof, cfg) -> RiskModel
def bias_statistic(r_p: pd.Series, pred_vol: pd.Series, window: int = 252) -> pd.Series   # std(r_t / σ̂_{t-1})
```
`RiskModel.cov()` becomes a selectable `cov_estimator="factor"` in `ConstructionConfig` (SPEC-04 §04.5) and in SPEC-12 allocators.

## 10.4 Neutralisation & attribution (`research/attribution.py`)
```python
def neutralize(scores: pd.DataFrame, rm: Callable[[pd.Timestamp], RiskModel], factors: Sequence[str]) -> pd.DataFrame
def residual_ic(scores, fwd, rm, factors) -> pd.Series
def attribute(returns: pd.Series, factor_returns: pd.DataFrame, hac_lags: int = 5) -> AttributionResult
    # alpha (ann.), betas, HAC t-stats, R², rolling exposures
def placebo(universe_returns: pd.DataFrame, top_k: int, n_sims: int = 500, long_short: bool = True, seed: int = 0) -> pd.DataFrame
class FactorExposureBounds(BaseModel): bounds: dict[str, tuple[float, float]]   # in σ units, e.g. {"size": (-0.2, 0.2)}
```

**New research gate G2b** (added to `04_validation_protocol.md` between G2 and G3). The prereg declares which factors are the *intended* edge; those are excluded from neutralisation. Every one of the following must hold:
- residual IC t_HAC ≥ 2, **or** residual IC ≥ 50% of raw IC;
- strategy alpha t_HAC ≥ 2 against the model's factor returns;
- strategy Sharpe above the 95th percentile of the placebo distribution (random top-k portfolios from the same universe and the same rebalance schedule);
- unintended style exposures within `FactorExposureBounds` in at least 95% of rebalances.

## 10.5 Acceptance criteria
* **AC-10.1** On synthetic data generated from a known B and f with noise:
  - estimated f has correlation > 0.95 with the true f;
  - cap-weighted sector returns sum to 0 within 1e-10.
* **AC-10.2** Residuals are WLS-orthogonal to every exposure column: |Bᵀ W ε| < 1e-8.
* **AC-10.3** `cov()` is symmetric PSD, and positive definite whenever D > 0.
* **AC-10.4** FEAT-CAUSAL for exposures: recomputing on a subset of history equals the full run.
* **AC-10.5** OOS bias statistic for 100 random portfolios: median in [0.9, 1.1] on synthetic data.
* **AC-10.6** Knockout test: MVO-LW using the factor covariance has lower realised OOS vol than MVO using the sample covariance, on the regime generator.
* **AC-10.7** Gate G2b behaviour:
  - a synthetic strategy that is pure size exposure has residual IC ≈ 0 and **fails**;
  - a synthetic strategy built on planted idiosyncratic alpha **passes**;
  - the placebo result is reproducible from its seed.

## 10.6 Risks & mitigations
- **No fundamentals means no value/quality factors**, so the model under-explains. Report the factor-set coverage and R² per date.
- **Small universes (< 100 names) make sector factors noisy.** Merge sectors, or fall back to market + styles.
- **Collinearity of beta and volatility.** Monitor VIF; orthogonalise.
- **Over-neutralising strips the intended edge.** The prereg names the intended factors.
