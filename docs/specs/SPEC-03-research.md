# SPEC-03 — Research toolkit (`quantfund.research`)

## 03.1 Information coefficient (`research.ic`) — ML4T ch7, Cookbook ch10
* `ic_series(scores, fwd_returns, method="spearman")` → `Series[date]`: per-date rank correlation across symbols (dates with < `min_names`=5 valid pairs → NaN).
* `ic_summary(ic)` → `{mean, std, icir = mean/std, t_hac (Newey-West, lags = h), pct_positive, n}`.
* `ic_decay(scores, open_px, horizons=[1,5,10,21,63], convention="next_open")` → mean IC per horizon using the execution convention `open_{t+1+h}/open_{t+1} − 1`. **Never** `open_{t+h}/open_t` with a close-t score: the open_t→close_t move is already known (found in testing; regression test `test_ic_decay_uses_execution_convention_no_lookahead`).
* `quantile_returns(scores, fwd, q=5)` → mean fwd return per quantile per date and the top−bottom spread; `monotonicity` = Spearman(quantile index, mean return).
* `rank_autocorrelation(scores, lag=1)` (turnover proxy).
* `fold_ic_stats(ic, folds)` → per-fold mean IC, **sign consistency** = fraction of folds whose sign equals the median sign.
* **AC-03.1.1** scores = fwd returns ⇒ IC = 1. Independent noise ⇒ |mean IC| < 3·SE.

## 03.2 Purged walk-forward CV (`research.cv`) — ML4T ch6–7, Hands-On ch10
```python
@dataclass(frozen=True)
class WalkForwardConfig:
    train_min: int            # min training sessions
    test_size: int            # sessions per test fold
    label_horizon: int        # purge length in sessions (h)
    embargo: int = 0          # sessions dropped after each test fold from later trains (only relevant for non-anchored reuse)
    expanding: bool = True    # False = rolling with window train_min
    step: int | None = None   # default = test_size
class PurgedWalkForward:
    def split(self, dates: pd.DatetimeIndex) -> Iterator[tuple[np.ndarray, np.ndarray]]
```
* Train indices are all `< test_start − label_horizon` (purge). With rolling windows, train length = `train_min`.
* `PurgedKFold(n_splits, label_horizon, embargo)` for combinatorial use: removes from train any index within `label_horizon` before a test block and within `embargo` after it.
* **AC-03.2.1** For every split, `max(train) + label_horizon < min(test)`. **AC-03.2.2** Test folds are disjoint and ordered. **AC-03.2.3** PurgedKFold: no train index in `[test_start − h, test_end + embargo]`.

## 03.3 Statistics (`research.stats`) — ML4T ch16, Hands-On ch7
* `sharpe(r, periods=252, rf=0)` — arithmetic: `mean(r−rf)/std(r)·√P` (ddof=1). The annualisation method is always stated in reports.
* `sharpe_se(sr_per_period, T, skew=0, kurt=3)` = `sqrt((1 − skew·SR + (kurt−1)/4·SR²)/(T−1))`.
* `probabilistic_sharpe(r, sr_benchmark=0)` = `Φ[(SR̂ − SR*)·√(T−1) / sqrt(1 − γ3·SR̂ + (γ4−1)/4·SR̂²)]` (per-period SR; γ4 = raw kurtosis).
* `expected_max_sharpe(n_trials, var_sr)` = `sqrt(var_sr)·[(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e))]`, γ = 0.5772156649.
* `deflated_sharpe(r, n_trials, var_sr_trials)` = PSR with SR* = expected_max_sharpe.
* `min_track_record_length(sr, sr_bench=0, alpha=0.05, skew, kurt)` = `1 + (1 − γ3 SR + (γ4−1)/4 SR²)·(z_α/(SR − SR*))²` periods.
* `sharpe_diff_bootstrap(r_a, r_b, n_boot=2000, block=None, seed)` → CI of ΔSharpe (stationary block bootstrap if `block`).
* `paired_ttest(r_a, r_b)`.
* `holm(pvalues, alpha)`, `benjamini_hochberg(pvalues, q)` → boolean reject masks.
* `newey_west_tstat(x, lags)`.
* **AC-03.3.1** PSR(SR̂ = SR*) = 0.5. **AC-03.3.2** DSR < PSR(0) whenever n_trials > 1. **AC-03.3.3** BH rejects ⊇ Holm rejects on the same p-values. **AC-03.3.4** Zero-mean noise: bootstrap CI covers 0.

## 03.4 Research ledger (`research.ledger.Ledger`) — ML4T ch6, Hands-On ch9 "graveyard"
Append-only JSONL. `record(Trial)` where `Trial = {trial_id, family, hypothesis, config, config_hash, data_hash, git_rev, seed, metrics, decision ∈ {explore, promote, reject, graveyard}, created_at}`. `n_trials(family)` feeds DSR. Records are never edited; a decision change is a new record referencing the old id.
* **AC-03.4.1** Records persist across instances; `n_trials` counts per family.

## 03.5 Forensics (`research.forensics.red_flags`) — Hands-On ch11
Input: daily returns (+ optional benchmark). Output: list of `Flag(name, value, threshold, severity)`:

| flag | condition | severity |
|---|---|---|
| `sharpe_high` | annual Sharpe > 2.0 | ERROR (>1.5 WARN) |
| `win_rate_high` | daily win rate > 65% | WARN |
| `mdd_too_small` | \|MDD\| < 0.5·CAGR (CAGR > 0) | ERROR |
| `profit_concentration` | top 10% of positive periods (monthly) > 50% of total profit | WARN |
| `rolling_12m_consistency` | < 60% of rolling 12m windows positive | WARN |
| `rolling_3y_vs_bench` | < 60% of rolling 3y windows beat benchmark (if benchmark given) | WARN |
| `short_sample` | < 3 years | WARN |
| `fullsample_normalisation` (`lint_signal`) | a signal column with \|mean\| < 0.05 and \|std−1\| < 0.05 over the *full* sample | WARN |

## 03.6 Report (`research.report.tearsheet`)
Plain-text/markdown tear sheet: metrics table (gross & net), cost-sensitivity grid (0, 0.5×, 1×, 2×, 3×), break-even cost, regime slices (risk-on/caution/crisis/recovery via trailing 60d vol vs expanding median × 6m trend vs expanding median — ML4T ch16), PSR/DSR, red flags.
