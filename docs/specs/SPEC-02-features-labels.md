# SPEC-02 — Features & labels (`quantfund.features`, `quantfund.labels`)

**Global invariant (FEAT-CAUSAL).** For every feature function `f` and every date `t`: `f(X)[t] == f(X[:t])[t]` ("subset recompute equals full run", Hands-On App. B). Enforced by a generic property test applied to *every* registered feature.

## 02.1 Transforms (`features.transforms`)
| function | definition |
|---|---|
| `log_returns(px, n=1)` | `ln(px_t / px_{t-n})` |
| `rolling_zscore(x, window, min_periods)` | `(x − mean_w)/std_w` (trailing) |
| `expanding_zscore(x, min_periods)` | expanding mean/std |
| `cs_rank(x)` | per-row percentile rank in (0,1], NaN-aware |
| `cs_zscore(x, clip=3)` | per-row z-score, clipped |
| `winsorize_cs(x, lower=0.01, upper=0.99)` | per-row quantile clip |
| `ewma_vol(r, halflife=20, annualize=252)` | `sqrt(EWM(r²)) * sqrt(252)` |

## 02.2 Volatility estimators (`features.volatility`) — ML4T ch8
* close-to-close: `std(r)·√252` over n.
* Parkinson: `σ² = 1/(4 ln 2) · mean[(ln H/L)²]`, annualised.
* Garman-Klass: `σ² = mean[ ½(ln H/L)² − (2 ln 2 − 1)(ln C/O)² ]`.
* Yang-Zhang: `σ² = σ²_overnight + k·σ²_open-close + (1−k)·σ²_RS`, `k = 0.34/(1.34 + (n+1)/(n−1))`, Rogers-Satchell `RS = ln(H/C)ln(H/O) + ln(L/C)ln(L/O)`.
* ATR (Wilder-simple): `TR = max(H, C_{t-1}) − min(L, C_{t-1})`; `ATR = mean_n(TR)`.
* **AC-02.2.1** On GBM with known σ, all estimators are within 15% of σ for n=252.

## 02.3 Momentum & reversal (`features.momentum`)
* `momentum(px, lookback=252, skip=21)` = `px_{t−skip}/px_{t−lookback} − 1` (12-1 momentum).
* `vol_scaled_momentum` = momentum / (daily vol over 126d · √(lookback−skip)).
* `reversal_z(px, window=21)` = −(px − SMA_w)/std_w(px).
* `distance_to_high(px, 252)` = px/rolling_max − 1.

## 02.4 Regimes (`features.regimes`) — Bernut ch4
All return values in {−1, 0, +1} (forward-filled where the book says so) using only data ≤ t.
* `breakout(high, low, n)`: +1 if `high == rolling_max_n(high)`, −1 if `low == rolling_min_n(low)`, else carry previous.
* `turtle(high, low, st=20, lt=50)`: +1 if both `breakout(lt)`, `breakout(st)` are +1; −1 if both −1; else 0.
* `ma_crossover(close, st=20, lt=50, kind="sma"|"ema")`: `sign(MA_st − MA_lt)`.
* `floor_ceiling(close, high, low, window=20)` (simplified, causal swing version): swing highs/lows = confirmed local extrema with a `window`-bar confirmation lag; regime flips bearish when a swing high prints below the previous swing high ("ceiling") and price closes below the last swing low; bullish symmetrically. Documented deviation: Bernut's multi-level fractal machinery is reduced to one level with explicit confirmation lag (no look-ahead).
* `regime_score(ohlc, weights)` = `Σ w_k·regime_k / Σ w_k` ∈ [−1, 1]. Default weights from Bernut: BO20 .1, BO50 .2, BO100 .1, TT20/50 .2, SMA20/50 .2, EMA20/50 .2, FC .25.
* **AC-02.4.1** On a monotone up-trend all regimes → +1; down-trend → −1. **AC-02.4.2** FEAT-CAUSAL holds.

## 02.5 Relative series (`features.relative`) — Bernut ch3
`relative_price(px, bench, fx=None, rebase=True)`:
1. If `fx` given it must be quoted *local units per 1 fund-currency unit*; `px_fund = px / fx`.
2. `rel = px_fund / bench`; if `rebase`: `rel *= bench.iloc[first_valid]` so the series starts at the stock's own price.
* **AC-02.5.1** A stock identical to the benchmark has a constant relative price.

## 02.6 Fractional differencing (`features.fracdiff`) — ML4T ch9
Weights `w_0 = 1`, `w_k = −w_{k−1}(d − k + 1)/k`, truncated when `|w_k| < thresh` (1e-4); fixed-width window. `min_d_stationary(x, grid=0..1 step .05, pvalue=.05)` picks the smallest d passing ADF on the *training window only*.
* **AC-02.6.1** d=0 returns the input; d=1 returns first difference.

## 02.7 Labels (`quantfund.labels`)
* `forward_returns(px, h)` = `px_{t+h}/px_t − 1` — **evaluation only**; module docstring marks it as look-forward by construction. Execution convention variant `forward_open_returns(open, h)` = `open_{t+1+h}/open_{t+1} − 1` (decide at close t, fill at next open; ML4T ch16).
* `triple_barrier(close, vol, h, k_up=1, k_dn=1)`: barriers at `±k·σ_t·√h` (σ_t daily, past-only); label = sign of first touch, vertical barrier at t+h → sign of return (or 0 if `zero_on_vertical`). Returns `(label, t_end)`.
* **Amended by SPEC-11 §11.1 (defect D1):** concurrency must be counted over (start, end], not [start, end]; the current implementation over-counts overlap.
* `uniqueness_weights(t_start, t_end)`: concurrency `c_t` = # labels alive at t; `ū_i = mean_{t∈[t_i, t_end_i]} 1/c_t`. **AC-02.7.1** Non-overlapping labels ⇒ all weights 1; fixed horizon h at every bar ⇒ mean weight ≈ 1/h (interior).
