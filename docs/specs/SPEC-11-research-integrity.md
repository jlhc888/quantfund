# SPEC-11 — Research integrity v2

> **Status:** §11.1–§11.7 and the hash-chained ledger (§11.9) are implemented in Phase 0/1. §11.8 (forecast-evaluation harness) and the rest of §11.9 are deferred.
> **Findings from implementation:**
> - Naive vs HAC t on overlapping 21-day labels: momentum 13.5 vs 3.7; short reversal −8.9 vs −3.2.
> - The non-overlapping random-control null still called short reversal at 21 days NOISE (p = 0.67).
> - A fifth verdict, INCONCLUSIVE, was added. It covers a signal that beats the null overall but is underpowered in each half, such as momentum at 21 days, which is ALIVE at h = 5.

**Extends SPEC-02 §02.7 and SPEC-03; amends `04_validation_protocol.md` G1/G3/G4.** Fixes defect D1.
**Sources:**
- ML4T 3e code: `label_diagnostics.effective_sample_size`, `uncertainty.py`, `cohort_metrics.py`, `research/lifecycle.py`, `registry/specs.py`.
- skills: the five-gate factor triage.
- packt-workshop: naive vs HAC t.
- Vibe-Trading: `bench_runner_strict` random control.
- alpha-skills: QT lint rules.
- qlib: expression window metadata.
- volatility-forecasting: DM/MCS/SPA methodology.
- options dashboard: pre-registration and shadow comparison.
- Hands-On: regime filter evaluated as a classifier.

## First principles
1. **The best of N zero-skill trials has Sharpe ≈ σ·√(2 ln N).** Deflation must count *independent* trials. Raw counts over-penalise correlated variants and under-penalise unrelated families.
2. **A test is only as good as its null.** Estimate the null empirically for *our* universe, horizon and label overlap: shuffle cross-sectionally within each date.
3. **Humans are the largest overfitting channel.** Rules that live only in documents get broken; enforce them in code.
4. **Most look-ahead is syntactic,** and an AST scan catches it for free.

## 11.1 Label uniqueness fix (amends SPEC-02 §02.7, closes D1)
A label anchored at bar s with end e earns returns over **(s, e]**, so concurrency is accumulated over `(s, e]`, not `[s, e]`.
`effective_sample_size(t_end) -> float` = Σ uniqueness weights.

The fix changes GBM sample weights, so ledger results from before it are not comparable. Bump the family version.
* **AC-02.7.2** 1-day labels on a gapless grid: every weight = 1 and N_eff = N.
* **AC-02.7.3** Fixed horizon h: interior mean weight within 1% of 1/h.
* **AC-02.7.4** Back-to-back labels (next start = previous end): all weights = 1.

## 11.2 G1 triage extensions (`research/ic.py`, `research/forensics.py`)
```python
def factor_uniqueness(score: pd.DataFrame, library: dict[str, pd.DataFrame]) -> pd.Series       # |mean per-date rank corr| (mean |ρ| has a noise floor ≈ √(2/π)/√N)
def capacity_estimate(weights, adv_usd, nav, max_pct_adv=0.05) -> float                          # max NAV before cap binds
def ic_tripwires(ic_by_h: pd.Series, mean_ic: float) -> list[Flag]
    # IC > 0.10 -> ERROR "ic_implausible"; IC(h_max) >= 0.9·IC(h_min) -> WARN "non_decaying_ic"
ic_summary(...) -> {..., "t_naive", "t_hac", "hac_inflation": t_naive / t_hac}
def ic_triage(scores, fwd, *, random_control: bool = True, n_controls: int = 50, seed: int = 0, horizon: int)
    -> dict   # ic_mean/train/valid, null_ic_p95/p05, p_value, verdict ∈ {ALIVE, REVERSED, TRAIN_ONLY, INCONCLUSIVE, NOISE}
```
- **Random controls** permute scores across symbols *within each date*, which preserves coverage and time structure.
- For h > 1, IC is evaluated on non-overlapping dates.

**G1 additions:**
- uniqueness < 0.7 against the existing library (the prereg may override, with written justification);
- capacity ≥ the target NAV;
- no ERROR tripwire;
- verdict ALIVE: the IC exceeds the 95th percentile of the null, consistently in both train and validation.
* **AC-11.2.1** A duplicate of a library factor has uniqueness ≈ 1 and fails.
* **AC-11.2.2** A leaked feature (forward return + noise) trips `ic_implausible` and `non_decaying_ic`.
* **AC-11.2.3** On AR(1) IC with ρ = 0.8, `hac_inflation` > 2.
* **AC-11.2.4 (revised after implementation)** Pure noise is called ALIVE at most 2 times in 40 seeds. The original wording, "NOISE ≥ 95%", cannot hold: TRAIN_ONLY, REVERSED and INCONCLUSIVE each fire about 5% of the time on noise by construction.
* **AC-11.2.5** The planted synthetic signal gets ALIVE.

## 11.3 Static leak linter (`devtools/leaklint.py`, CLI `quantfund lint --leak`, CI step)
Rules (AST plus notebook source cells):

| rule | pattern | default severity |
|---|---|---|
| QL001 | `.shift(-k)` outside `labels/` | ERROR |
| QL002 | `rolling(..., center=True)` | ERROR |
| QL003 | `bfill` / `fillna(method="bfill")` | ERROR |
| QL004 | `fit`, `fit_transform`, `SelectKBest`, `mutual_info_*` outside a split-aware wrapper | WARN |
| QL005 | `.merge` / `.join` without `on=` | WARN |
| QL006 | name matching `fwd|forward|target|label` assigned from `pct_change` outside `labels/` | ERROR |
| QL007 | expanding or full-sample `.mean()` / `.std()` assigned to a signal | WARN |

Exemptions are inline only: `# leaklint: allow QL00x <reason>`.
* **AC-11.3.1** A seeded fixture yields exactly one finding per rule.
* **AC-11.3.2** `src/` has zero un-annotated ERRORs.

**Causal window metadata (qlib idea).** Registered features declare `lookback: int` and `lookahead: int = 0`, and labels declare `lookahead = h`. When the pipeline is built:
- any feature with `lookahead > 0` is rejected;
- the purge must be ≥ max(label lookahead);
- the embargo must be ≥ max(feature lookback) whenever train data follows test data.

## 11.4 Selection-bias suite (`research/selection.py`)
```python
def effective_trials(R: pd.DataFrame, method: Literal["eigen_entropy", "marchenko_pastur"] = "eigen_entropy") -> float
    # ER: exp(entropy of normalised eigenvalues of corr(R)); MP: # eigenvalues > (1 + sqrt(K/T))²
def deflated_sharpe(r, n_trials: float, var_sr_trials=None) -> float        # accepts fractional K
def pbo_cscv(perf: pd.DataFrame, n_splits: int = 16) -> dict              # {pbo, logit_dist, degradation_slope}
def whites_reality_check(R: pd.DataFrame, r_bench: pd.Series, block: int, n_boot=2000, seed=0) -> dict
def hansen_spa(R, r_bench, block, n_boot=2000, seed=0) -> dict
def sharpe_se(r, autocorr: bool = True) -> float                          # Lo/Mertens with ρ1 term
def cohort_report(ledger: Ledger, family: str) -> CohortMetrics           # raw K, ER K, MP K, DSR each, PBO, RC p
```
**Ledger change:** every trial stores its daily OOS return series (Parquet keyed by `trial_id`), so cohorts can be recomputed.

**G3 changes:**
- DSR uses ER-effective K, with raw K always shown alongside;
- add **PBO ≤ 0.25**;
- add **Reality Check p ≤ 0.10**.

* **AC-11.4.1** Effective K:
  - K identical series → ER K = 1;
  - K independent noise series → ER K within ±10% of K.
* **AC-11.4.2** PBO:
  - noise variants → mean PBO across datasets within 0.5 ± 0.1. A single dataset varies with sd ≈ 0.15, so the original single-dataset wording was too strict;
  - one planted signal among noise → PBO < 0.1.
* **AC-11.4.3** The Reality Check p-value is approximately uniform under the null: KS test over 200 seeds, p > 0.01.
* **AC-11.4.4** `sharpe_se(autocorr=True)` > the iid SE for AR(1) ρ = 0.3 returns.

## 11.5 Pre-registration in code (`research/prereg.py`)
`Prereg` (pydantic, YAML) records:
- hypothesis and mechanism (G0);
- intended factors (SPEC-10 G2b);
- dev/holdout windows;
- primary metric and binary decision rules;
- the declared family and candidate grid.

Its sha256 is stamped on every ledger trial in that family, and a trial whose config falls outside the declared grid is labelled `exploratory` (it can never be locked).

## 11.6 Research lifecycle lock (`research/lifecycle.py`)
```python
class Stage(StrEnum): DEVELOPMENT="DEVELOPMENT"; LOCKED="LOCKED"; HOLDOUT_PASSED="HOLDOUT_PASSED"; HOLDOUT_FAILED="HOLDOUT_FAILED"
@dataclass(frozen=True)
class CandidateSet:
    set_id: str; family: str; trial_ids: tuple[str, ...]; protocol: dict; comparable_fields: frozenset[str]
    @classmethod
    def create(cls, ledger, trial_ids, comparable_fields=frozenset()) -> "CandidateSet"
        # raises on protocol mismatch (universe hash, label def, CV spec, cost model, exec convention, window)
@dataclass(frozen=True)
class ResearchLock:
    lock_id: str; candidate_set_id: str; selected_trial: str; metric: str
    code_rev: str; config_hash: str; data_hash: str; holdout_window: tuple[date, date]; prereg_hash: str
class Lifecycle:                                  # persisted with AtomicJSON + Journal (SPEC-08 §08.1)
    def lock(self, cs: CandidateSet, metric: str = "dsr") -> ResearchLock     # must select argmax(metric)
    def run_holdout(self, lock_id: str, fn) -> HoldoutResult                   # one call per lock, ever
    def state(self, family: str) -> Stage
```
- Every tear sheet carries an evidence label: `synthetic | dev_backtest | holdout | shadow | canary | live`.
- The live approval (SPEC-08 §08.4) requires `HOLDOUT_PASSED`.

* **AC-11.6.1** Locking a non-argmax trial raises.
* **AC-11.6.2** A second `run_holdout` raises, even after a process restart.
* **AC-11.6.3** A dirty git tree or a changed config/data hash at holdout time raises.
* **AC-11.6.4** A candidate set mixing cost models raises unless `cost_model ∈ comparable_fields`.
* **AC-11.6.5** A holdout window overlapping any dev fold raises.

## 11.7 Artifact lineage (`research/lineage.py`)
Every artifact (feature frame, label frame, prediction frame, backtest result) gets:
- a **spec hash** = sha256 of canonical JSON of (function name, params, input artifact hashes, data snapshot hash, code rev, dirty-diff hash);
- storage under `artifacts/<kind>/<spec_hash>/` with a manifest.

Loading an artifact whose inputs changed raises `StaleArtifact`. No pickles: artifacts are Parquet plus JSON.
* **AC-11.7.1** Changing the label horizon invalidates the predictions and the backtest built on them, but not the features.
* **AC-11.7.2** Rebuilding with identical inputs produces the same hash.

## 11.8 Forecast-evaluation harness (`research/forecast_eval.py`)
Used to compare volatility forecasts (risk model, vol targeting, options):
- losses QLIKE (for risk) and MSE (for alpha) against a realised-variance proxy;
- Diebold-Mariano test with HAC lag h−1;
- model confidence set (Hansen);
- subperiod and regime splits, including reversals.

Refits are walk-forward with a purge (the source paper leaks labels at every refit).
* **AC-11.8.1** On data simulated from GARCH, GARCH is in the 90% MCS and a constant forecast is not.
* **AC-11.8.2** DM is symmetric under swapping models (statistic sign flips).

## 11.9 Smaller additions
- **Regime overlays as classifiers:** any on/off filter is scored by payoff-weighted precision and recall against an always-on baseline (Hands-On).
- **Baseline-adjusted hit rate:** hit rate is reported against the zero-edge expectation of the payoff shape. A short 20-delta put "wins" about 80% of the time with zero edge.
- **Smoothing and staleness diagnostics** on strategy returns: the Getmansky-Lo-Makarov θ, with BH-FDR across the book.
- **Factor decay monitor:** rolling IC with a CUSUM change point. It proposes retirement, but a human always confirms.
- **Hash-chained ledger:** ledger lines use the same chain as the Journal (SPEC-08 §08.1), so the trial count cannot be silently edited.
