# SPEC-12 — Portfolio construction v2

> **Status:** implemented in Phase 4 (`portfolio/optim.py`, `hierarchical.py`, `hygiene.py`, `sleeves.py`,
> `models/expected_returns.py`; construction allocators `min_cvar`, `min_cdar`, `risk_budget_cvar|cdar`, `nco`,
> `herc`; `cov_estimator: factor`; `no_trade_band`). Backtest ⇄ live parity re-verified with factor covariance and
> the band switched on (exact).
> **Findings and amendments:**
> - **AC-12.2.1** holds against `historical_cvar` only after defect D9: ties at VaR are generic at the optimum.
> - **AC-12.2.2 amended** to "variance of the min-CVaR book ≤ 1.01 × min variance" (and L1 < 0.1). At T = 20k the
>   5% tail holds 1000 points and its sampling noise moves weights by 0.02-0.07 L1 along a flat variance valley.
> - **AC-12.2.5:** min-CVaR passes the drawdown gate (5/8 seeds ≥ 60%). **Min-CDaR does not** (4/8), so it is not
>   preferred over ERC on this evidence.
> - **AC-12.3.2:** budgets met within 1e-3 for mv, EVaR and CVaR at T = 5000. **CDaR amended to 3e-2**: its 5% tail
>   is one or two drawdown episodes, so the subgradient is too coarse for exact unequal budgets.
> - **AC-12.7.1** holds for continuous-weight books (daily score-weighted: turnover −12%, Sharpe no worse in 6/10
>   seeds). On a monthly quantile book the band barely binds (it trades whole names) and Sharpe changes are noise.
>   Default stays `no_trade_band = 0`.
> - **NCO** beats MVO-LW out of sample in 10/10 seeds on block-correlated data (T/N = 3).
> - **"DEA bands"** for sleeves are implemented as each sleeve's own drawdown-based risk appetite (Bernut).
> - `te_max` is enforced by SLSQP only; the final L1-projection LP does not re-check the quadratic constraint.

**Extends SPEC-05 §05.2, §05.5 and SPEC-04 §04.5.**
**Sources:** Riskfolio-Lib (CVaR/CDaR LPs, EVaR, risk budgeting, NCO/HERC, MP denoising, Black-Litterman, factor/asset constraints: re-implemented, used as a test oracle only), Quantopian (optimiser template), toraniko/ML4T (no-trade band), options dashboard (hysteresis), Bernut (bootstrap Kelly with disasters).

## First principles
1. **Allocate on the measure you are judged on.** Our governance is drawdown-based (risk_appetite and the drawdown ladder), but our allocators are variance-based. A min-variance book can concentrate in assets whose losses *cluster*. CVaR penalises only the tail, and CDaR penalises persistent drawdowns. Both are linear programs. With Gaussian scenarios they reduce to min-variance, so nothing is lost when tails are normal.
2. **Constraints belong inside the optimiser.** Clipping and rescaling after optimisation is no longer optimal and can break other targets: scaling the gross can re-introduce sector net. An L1 turnover budget turns the cost model into a hard, respected limit.
3. **Expected returns are the noisiest input.** Shrink them toward a zero-alpha prior in proportion to their measured skill, IC (Black-Litterman / Grinold).
4. **Solve small, well-conditioned problems.** NCO optimises inside clusters, then across clusters, so a single near-singular block cannot blow up the whole solution.

## 12.1 Interface change
Allocators take a context instead of only `cov`:
```python
@dataclass(frozen=True)
class AllocContext:
    cov: pd.DataFrame | None
    returns: pd.DataFrame | None          # scenario matrix T×N (trailing window, ≤ t)
    mu: pd.Series | None = None
    w_prev: pd.Series | None = None
    constraints: "LinearConstraints | None" = None
    bounds: tuple[float, float] = (0.0, 1.0)
Allocator = Callable[[AllocContext], pd.Series]
```
Existing allocators are wrapped, so AC-05.2.x still hold. Solver: `scipy.optimize.linprog(method="highs")` for LPs and SLSQP for the smooth problems (ADR-13). cvxpy is an optional extra.

## 12.2 Tail-risk allocators and measures
```python
def min_cvar(ctx, alpha: float = 0.05) -> pd.Series            # Rockafellar-Uryasev LP
def min_cdar(ctx, alpha: float = 0.05, compounded: bool = False) -> pd.Series
# risk/measures.py additions
def cdar(r: pd.Series, alpha=0.05) -> float
def evar(r: pd.Series, alpha=0.05) -> float                     # inf_{z>0} z·log(mean(exp(-r/z))/alpha)
```
- **Scenarios:** a trailing window of 504 days or more, optionally augmented with stressed windows (SPEC-05 §05.9).
- **α ≥ 5%,** because 5% of 500 days is only 25 observations.
- Weight caps are always on.
- The LP's uncompounded drawdown is documented; realised performance is always measured with compounded drawdown.

* **AC-12.2.1** The LP objective equals `historical_cvar(returns @ w)` within 1e-8.
* **AC-12.2.2** With i.i.d. Gaussian scenarios (T = 20k), min-CVaR weights are within 0.02 L1 of min-variance weights.
* **AC-12.2.3** Property test: `evar ≥ cvar ≥ var`.
* **AC-12.2.4** CDaR of the min-CDaR portfolio ≤ CDaR of the EW, inverse-vol and ERC portfolios on the same scenarios.
* **AC-12.2.5** Robustness gate (not a hard win): on the fat-tailed regime generator, OOS max drawdown is not worse than ERC in ≥ 60% of seeds.

## 12.3 Generalised risk budgeting (assets and strategy sleeves)
For a positively homogeneous risk measure R (degree 1), Euler gives `R(w) = Σ w_i ∂_i R`. Solve `min R(y) − c·Σ b_i log y_i`, then normalise.
```python
def risk_budget(ctx, budgets: pd.Series | None = None, rm: Literal["mv","cvar","cdar","evar"] = "mv", alpha=0.05) -> pd.Series
def risk_contributions(w, ctx, rm="mv", alpha=0.05) -> pd.Series     # analytic for mv; E[-r_i | loss ≥ VaR] for cvar
```
New `portfolio/sleeves.py` allocates **across strategies** in the registry: risk budgets per sleeve, combined with Bernut's DEA bands (failure-geometry caps).
* **AC-12.3.1** `rm="mv"` matches the existing `risk_parity` within 1e-4.
* **AC-12.3.2** For every rm, risk contributions divided by total risk equal the budgets within 1e-3.
* **AC-12.3.3** Contributions sum to R(w) within 1e-6.

## 12.4 Linear constraints inside the solver
```python
ConstraintRow = {"kind": "factor"|"sector"|"asset"|"net"|"gross"|"beta", "name": str, "sign": "<="|">=", "value": float, "enabled": bool}
@dataclass(frozen=True)
class LinearConstraints:
    A: np.ndarray; b: np.ndarray; names: list[str]
    turnover_max: float | None = None      # Σ|w - w_prev| ≤ τ  (auxiliary t ≥ ±(w - w_prev))
    te_max: float | None = None            # tracking error vs benchmark weights (SLSQP)
def build_linear(rows: list[ConstraintRow], exposures: pd.DataFrame, sectors: pd.Series, betas: pd.Series) -> LinearConstraints
class Infeasible(Exception): binding: list[str]
```
- Factor bands use SPEC-10 exposures.
- The turnover budget is **total L1**, not per asset (Riskfolio's per-asset version has the wrong meaning for a cost budget).
- On `Infeasible`, construction returns the previous weights plus an alert; it never trades a silently relaxed book.
- Post-hoc `apply_constraints` (SPEC-05 §05.5) stays only as a *logged* fallback.
* **AC-12.4.1** The output satisfies every enabled row to 1e-9.
* **AC-12.4.2** `turnover_max = 0` returns `w_prev`.
* **AC-12.4.3** An infeasible rule set raises `Infeasible` naming the binding rows.
* **AC-12.4.4** Property test: random feasible rule sets are always satisfied.

## 12.5 Hierarchical v2: NCO, HERC, denoising
```python
def denoise_mp(cov: pd.DataFrame, q: float, detone: bool = False, n_market: int = 1) -> pd.DataFrame
    # Marchenko–Pastur: replace eigenvalues below λ+ by their mean; preserve trace & diagonal
def nco(ctx, inner: str = "min_variance", outer: str = "min_variance", k: int | None = None,
        linkage: str = "ward", codependence: Literal["pearson","spearman"] = "pearson") -> pd.Series
def herc(ctx, rm: str = "mv", k: int | None = None) -> pd.Series
def gap_statistic_k(dist: np.ndarray, max_k: int) -> int
```
- A detoned matrix is used **only** for clustering, never inverted.
- The method for choosing the cluster count is fixed (gap statistic), not tuned.
* **AC-12.5.1** On a block-diagonal Σ with k blocks:
  - the gap statistic recovers k;
  - NCO-minvar equals the global min-variance solution within 1e-6.
* **AC-12.5.2** `denoise_mp` preserves the trace and the diagonal, returns a PSD matrix, and lowers the condition number.
* **AC-12.5.3** On synthetic block-correlated data with T/N = 3, NCO's OOS variance ≤ MVO-LW's in ≥ 70% of seeds.

## 12.6 Black-Litterman bridge (`models/expected_returns.py`)
```python
def views_from_scores(scores: pd.Series, ic: float, vol: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]
    # Grinold: Q_i = IC · σ_i · z_i ; Ω from IC standard error (prior folds only)
def black_litterman(cov, w_eq, P, Q, Omega=None, delta=2.5, tau=None) -> tuple[pd.Series, pd.DataFrame]
```
- IC must come from **prior folds only**; in-sample IC is look-ahead.
- Agent proposals (SPEC-13) enter as view rows whose confidence is bounded by that agent's measured IC.
* **AC-12.6.1** No views → µ = Π.
* **AC-12.6.2** Ω → 0 → Pµ = Q within 1e-8.
* **AC-12.6.3** Ω → ∞ → µ → Π.
* **AC-12.6.4** The posterior covariance is ≥ Σ (the difference is PSD).

## 12.7 Rebalance hygiene
- **No-trade band:** skip a trade when `|w_target − w_current| < band_i`, where `band_i = k·cost_i / (σ_i·IC)` (the trade's cost exceeds its expected alpha). Always skip trades below `min_trade_notional`.
- **Lot-rounding sanity:** after rounding, `|w_rounded − w_target| ≤ lot·price/NAV`.
- **Hysteresis regime state machine** (generic): enter state S when `x > θ_in` for n days, leave when `x < θ_out` (θ_out < θ_in). This removes overlay flip-flopping and turnover.
* **AC-12.7.1** With the band on, turnover is ≤ the turnover with it off. On the synthetic data, net Sharpe is no worse in ≥ 60% of seeds.
* **AC-12.7.2** The hysteresis machine never changes state more than once per n days on noise.

## 12.8 Bootstrap Kelly for sleeves (Bernut, options dashboard)
Kelly fraction per sleeve from a **block bootstrap** of its OOS returns with injected disasters (worst historical day × 2, at probability p), then the 10th percentile across bootstrap draws × ½.

`f* ≤ 0` is a *signal*: the sleeve gets no risk budget.
* **AC-12.8.1** A zero-mean sleeve gets a fraction ≤ 0.
* **AC-12.8.2** Adding a disaster never increases the fraction.
