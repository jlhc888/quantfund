# SPEC-05 — Portfolio, risk, costs

## 05.1 Covariance (`risk.covariance`)
* `sample_cov(r)`; `ewma_cov(r, halflife=60)`; `ledoit_wolf(r)` (constant-correlation or sklearn LW to scaled identity); all return PSD matrices (eigenvalue floor 1e-10).
* **AC-05.1.1** Output symmetric PSD; LW shrinkage intensity ∈ [0,1].

## 05.2 Allocators (`portfolio.allocators`) — input: selected names (+ sign), covariance; output: weights summing (in |w|) to 1
| allocator | formula |
|---|---|
| `equal_weight` | `1/N` |
| `inverse_vol` | `w ∝ 1/σ_i` |
| `risk_parity` (ERC) | solve `w_i(Σw)_i = σ_p²/N`, `w ≥ 0`, `Σw = 1` (cyclical coordinate / scipy) |
| `hrp` | López de Prado: `d_ij = sqrt(½(1−ρ_ij))`, single-linkage, quasi-diagonalise, recursive bisection with `α = 1 − V₁/(V₁+V₂)`, V = inverse-variance cluster variance |
| `min_variance` | `w ∝ Σ⁻¹1` (Ledoit-Wolf Σ), long-only via clip+renormalise or scipy |
| `mean_variance` | max `wᵀμ − (λ/2)wᵀΣw` s.t. bounds, Σw=1 (SLSQP) |
* **AC-05.2.1** All return finite, non-negative weights summing to 1 for long-only input. **AC-05.2.2** ERC: risk contributions equal within 1e-4. **AC-05.2.3** For diagonal Σ, HRP = inverse-variance and ERC = inverse-vol.

## 05.3 Sizing (`portfolio.sizing`) — Bernut ch6
* `shares = floor_to_lot(target_value / unit_price, lot)` — **round toward zero**.
* `risk_budget_shares(nav, risk_pct, stop_distance)` = `nav·risk_pct/stop_distance`.
* `kelly_fraction(win_rate, avg_win, avg_loss)` = `W/|avg_loss| − (1−W)/avg_win`; `fractional_kelly(·, fraction=0.5, cap)`.
* `continuous_kelly(mu, sigma)` = `μ/σ²`.
* **AC-05.3.1** Never rounds a position up beyond target.

## 05.4 Overlays (`portfolio.overlays`)
* **Vol targeting** (ML4T ch17/19): `scale_t = min(σ_target/σ̂_{p,t−1}, max_leverage)`, σ̂ from trailing EWMA (halflife 20) of realised *portfolio* returns, one-step lag.
* **Risk appetite** (Bernut ch8): with equity curve E,
  ```
  dd_t   = E_t / max_{s≤t} E_s − 1                    (≤ 0)
  norm_t = 1 − min(dd_t / dd_tol, 1)                   (dd_tol < 0; 1 at peak, 0 at tolerance)
  smooth = EWM(norm, span)
  power  = aggressive: min_risk/max_risk ; conservative: max_risk/min_risk ; linear: 1
  risk_t = min_risk + (max_risk − min_risk) · smooth_t ** power
  ```
  Used as a **gross multiplier**. Must be computed recursively on realised equity inside the engine (path dependent).
* **AC-05.4.1** At the equity peak multiplier = max_risk; at dd ≤ dd_tol (after smoothing converges) = min_risk; monotone in dd.

## 05.5 Constraints (`portfolio.constraints.apply_constraints`)
In order: (1) per-name cap `|w_i| ≤ w_max` with excess redistributed pro rata (iterative), (2) gross `Σ|w| ≤ gross_max` (scale), (3) net band `net_min ≤ Σw ≤ net_max` (shift the offending leg), (4) drop |w| < `min_weight`. Returns weights + list of binding constraints.
* **AC-05.5.1** Output always satisfies all constraints.

## 05.6 Risk measures (`risk.measures`) — ML4T ch19, Hands-On ch7
`drawdown_series`, `max_drawdown`, `drawdown_table(top=5)` (peak, trough, recovery, depth, duration), `ulcer_index = sqrt(mean(dd²))`, `historical_var(r, α=0.95)` = −quantile(r, 1−α), `historical_cvar` = −mean(r | r ≤ −VaR), `parametric_var`, `cornish_fisher_var`, `kupiec_pof(exceptions, n, α)`.
* **AC-05.6.1** CVaR ≥ VaR.

## 05.7 Exposure (`risk.exposure`) — Bernut ch8
`exposures(weights, betas, sectors)` → `{gross = Σ|w|, net = Σw, net_beta = Σ w·β, n_long, n_short, largest_smallest_ratio, hhi = Σw², effective_n = 1/HHI, sector_net{...}}`. `rolling_beta(r, r_m, window=252)` with cov/var, shifted (known at t).

## 05.8 Limits & kill switch (`risk.limits`, `risk.killswitch`) — ML4T ch19, 25, 26
* `RiskLimits` (pydantic): `max_weight=0.10, max_gross=1.5, net_min=-0.1, net_max=1.0, max_sector_net=0.35, max_order_notional_pct=0.10, daily_loss_halt=-0.03, max_drawdown_halt=-0.20, max_turnover_per_rebalance=1.0`.
* Drawdown ladder (calibrated to strategy vol; defaults): `−5% WATCH (log)`, `−10% REDUCE (×0.5 gross)`, `−15% NO_NEW_RISK`, `−20% HALT (flatten via orders)`.
* `KillSwitch(state_path)` — **latched & persisted**: once tripped (manual or by rule) it stays tripped across restarts until `reset(operator, reason)`; every trip/reset appended to an audit log. Levels: `PAUSE_SIGNALS`, `CANCEL_ORDERS`, `FLATTEN`, `SHUTDOWN`.
* **AC-05.8.1** Trip → new instance on same path is still tripped. **AC-05.8.2** Ladder returns correct action for each dd.

## 05.9 Stress (`risk.stress`) — ML4T ch19
`scenario_pnl(weights, betas, scenarios)` for factor shocks (market −10/−20/−35%) and the cost-stress matrix (moderate: vol×1.5, spread×2, impact×1.5; severe ×2/×3/×2; crisis ×3/×5/×3). `historical_replay(weights, returns, windows)`.

## 05.10 Drift (`risk.drift`) — ML4T ch19/26
`psi(expected, actual, bins=10)` = `Σ (a_i − e_i)·ln(a_i/e_i)` with quantile bins from `expected`, ε-floored. Thresholds: < 0.10 none, 0.10–0.25 investigate, > 0.25 significant. **AC-05.10.1** identical samples → PSI ≈ 0; shifted mean by 1σ → PSI > 0.25.

## 05.11 Costs (`costs.models`) — ML4T ch18
All in **bps of notional, one-way**:
```
cost_bps = commission_bps + half_spread_bps + η · σ_daily · sqrt(Q / ADV) · 1e4
```
`CostModel(commission_bps=1.0, half_spread_bps=2.0, impact_eta=0.2, min_commission=0.0)`; `cost(notional, adv_notional, sigma_daily)` → currency. Multipliers allow the sensitivity grid & stress scenarios. `capacity(participation_max, adv, daily_turnover)` = `ρ·ADV/τ`. `break_even_cost(gross_returns, turnover)` = `mean(gross)/mean(turnover)`.
* **AC-05.11.1** Cost is monotone increasing in Q and concave in Q for the impact term.
