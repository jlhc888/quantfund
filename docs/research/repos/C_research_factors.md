# Group C — Research, factors, ML and book code

Scope: 14 repositories covering factor libraries, factor risk models, leakage-safe ML workflows, volatility forecasting, research-process tooling and three book code bases. I read each one against our design (docs/01–04, SPEC-01..07, and the `src/quantfund` layout). I treated all repo content as untrusted data and executed none of it. Paths below are relative to `scratchpad/forks/<repo>/`.

Headline: two repos have ideas we should build. **toraniko-alpha101** shows how a cross-sectional factor risk model and an Alpha101 operator library are put together, though both need fixes before we use them. **machine-learning-for-trading** (ML4T 3e case-study code) has a more mature research-governance layer than ours: research locks, candidate sets, correlation-aware trial counting, PBO and reality checks. Most other repos are small, contain teaching material, or are a marketing wrapper around weak methods. Reading ML4T also turned up a probable off-by-one bug in our own `labels.uniqueness_weights` (Proposal 1).

---

## 1. Group summary

| Repo | What it is | Quality (1-5) | Verdict | Best idea in one line |
|---|---|---|---|---|
| machine-learning-for-trading | ML4T 3e book code: 27 chapters, 9 case studies, research registry, `ml4t-*` library consumers | 5 | **Adopt ideas** | Research lock + candidate set, so the holdout is one-shot and selection is checked in code; effective-K DSR, PBO, White RC |
| toraniko-alpha101 | Polars factor model (market + sector + style WLS) plus an audited Alpha101 implementation and report | 4 | **Adopt ideas (with fixes)** | Daily cross-sectional WLS with a sum-to-zero sector constraint; Alpha101 operator semantics pinned by tests |
| skills | 61 ML4T `SKILL.md` checklists (WRONG/CORRECT patterns, guardrails) | 4 | **Adopt ideas** | Five-gate factor triage: significance, stability, decay, uniqueness, capacity, plus "IC > 0.10 ⇒ suspect leakage" |
| packt-workshop | Compact ETF version of the ML4T pipeline plus a brief for a coding agent | 4 | **Reference / adopt one idea** | Report naive and HAC t side by side (3.02 vs 0.94 on the same data); PIT eligibility table |
| volatility-forecasting | SSRN paper: GARCH/HAR/GBM vol horse race with DM, MCS and SPA | 3 | **Adopt methodology, not models** | QLIKE + DM(HAC, h−1) + MCS + subperiod reversal reporting |
| quantopian_research_public | Quantopian lecture notebooks and algorithm templates | 3 | **Reference only** | Optimiser with `RiskModelExposure` + `DollarNeutral` + position bounds as the standard long/short template |
| Hands-on-Financial-Trading-…-2e | Book notebooks (Tanny) | 3 | **Reference / adopt one idea** | Score a regime filter as a payoff-weighted classifier against an always-on baseline |
| Research-Workflow | Template for AI-assisted academic research (Stata/R/Python) | 3 | **Reference only** | "Break-the-glass" rule: the agent stops before changing the I/O graph, pipeline order or parameters |
| alpha-skills | LLM "senior quant" factor mining, evaluation and autopilot skills | 2 | **Skip (one idea)** | Static look-ahead lint rules (negative shift, future functions, keyless merges) |
| b70-optimization-lab | Intel XPU LLM-inference benchmark lab; not finance | 2 | **Reference only** | Evidence-level labels and history on every claim (community-reported → verified → invalid/superseded) |
| Python-for-Algorithmic-Trading-Cookbook-2e | Book notebooks (Strimpel): OpenBB, ArcticDB, VectorBT, Zipline, IB | 2 | **Reference only** | Versioned "as-of" data reads (ArcticDB); we already have this via Parquet |
| quant-lab-alpha | Tkinter GUI: FF5 regressions, block bootstrap, Markowitz | 2 | **Skip** | Geometric-length block bootstrap for wealth paths |
| Quant-Research | Five standalone toy scripts (XGBoost, Hawkes, GBM) | 1 | **Skip** | (Hawkes MLE is a correct textbook implementation) |
| Quant-Science | Docker quant stack plus one VectorBT notebook | 1 | **Skip** | (none we need) |

---

## 2. Per-repo analysis

### 2.1 machine-learning-for-trading (ML4T 3e) — quality 5

**Purpose.** The book's companion code. The chapter folders in this clone are mostly thin: large notebooks were filtered out at clone time, so I could not inspect per-chapter content. The valuable part is `case_studies/`. It holds nine end-to-end studies (us_equities_panel, etfs, us_firm_characteristics, cme_futures, fx_pairs, crypto_perps_funding, sp500_options, …), each with 20 numbered stage scripts and a `config/setup.yaml`. They are backed by a shared research registry (`case_studies/research/`, `case_studies/utils/`, about 42k lines).

**Architecture.**
- *Library layer* (imported, not vendored): `ml4t.diagnostic` (cross-sectional IC series, HAC IC stats, BH-FDR, DSR, White RC, MinTRL, Sharpe variance, `WalkForwardCV`/`CombinatorialCV`), `ml4t.backtest` (`Engine`, `TargetWeightExecutor`, `RebalanceConfig`), `ml4t.engineer` (feature registry, label uniqueness, `ffdiff`) and `ml4t.live` (`SafeBroker`, IB/Alpaca). Our module split maps one-to-one onto these packages.
- *Case-study SSOT.* `case_studies/us_equities_panel/config/setup.yaml` declares the decision cadence (`daily_close` snapshot, `next_bar_open` execution, the same as ours), cost class, era-dependent cost ranges (pre/post-decimalisation bps), borrow cost, rebalance no-trade thresholds (`min_weight_change: 0.005`, `min_trade_value: 100`), and a **staged sweep**: all signals go to the top-10 by equal-weight Sharpe, then allocation, then the top-1 for cost and risk overlays. The comments state explicitly that changing listed fields invalidates every downstream `backtest_hash`.
- *Research governance* (`case_studies/research/`):
  - `contracts.py`: `LifecycleState` = DEVELOPMENT → LOCKED → HOLDOUT_EVALUATED; `ExecutionTier` = canonical | preview.
  - `comparison.py` `CandidateSet.create`. Members must all be complete, canonical, validation-split results of the same kind. Any protocol difference not declared in `comparable_fields` raises "protocol-incompatible results". This is in effect a code-checked statement that the candidates are apples-to-apples.
  - `lifecycle.py` `Lifecycle.lock`. The selected backtest **must** be a member of the candidate set **and** must be the highest validation Sharpe (a "research lock must select highest validation backtest Sharpe" error). This stops anyone looking at the set and then promoting their favourite. The lock record holds the label artifact, feature artifacts, CV spec, training/prediction/backtest hashes, git commit and runtime provenance. It is canonical-JSON hashed and stored in SQLite, and only one lock per study is allowed. Holdout retraining must use a *distinct* CV interval. `_require_consistent_fold_parameters` rejects a holdout spec whose hyperparameters differ from the ones every validation fold resolved to, which closes a "swap alpha after locking" loophole. `stage_holdout` → `finalize_holdout` adds digest verification.
- *Uncertainty* (`utils/uncertainty.py`, `utils/cohort_metrics.py`). Per backtest: stationary bootstrap CIs, Newey-West mean SE, and a Sharpe SE that includes autocorrelation as well as skew and kurtosis (`_sharpe_se_lo`, "LdP-2025"). Per cohort (family, stage×label, label) it computes raw-K DSR plus **effective-K DSR via Marchenko-Pastur and effective-rank corrections** of the trial-return correlation matrix, a Rademacher anti-serum (RAS) bound, White's reality check against a stage baseline, and **PBO via CSCV** on the per-fold Sharpe matrix. Degenerate trials (constant predictions, null-IC folds) are excluded from K by a single shared SQL clause. The raw-K helper is explicitly deprecated because it over-counts trials when variants are correlated.
- *Diagnostics.* `utils/label_diagnostics.py` `effective_sample_size` documents that a label over horizon *h* consumes the *h* return intervals (i, i+h], not the *h+1* bars [i, i+h], so the closed form halves N for 1-day labels. `utils/cv_window.py` asserts that variant-horizon labels validate only after the primary label's fold stops training. `utils/factor_attribution.py` runs FF5+Mom regressions with HAC SE plus a **placebo benchmark** (random top-k long/short portfolios from the same universe). `utils/conformal.py` provides split-conformal widths with a label-horizon embargo, used for inverse-width sizing.

**Red flags.**
- The staged greedy sweep (top-10, then top-1) is itself a selection procedure. ML4T counts it in cohort K, but anyone copying the YAML without the cohort machinery would get un-deflated winners.
- Several `try/except Exception: pass` blocks in `compute_selection_adjustment` silently drop the DSR when it fails. A missing number then looks like "not computed" rather than "failed".
- `setup.yaml` comments mention fixing a "catastrophic degenerate output" caused by integer-share rounding at 100k initial cash. Lot rounding at small NAV is a real failure mode we should test for (our engine rounds down lots).

### 2.2 toraniko-alpha101 — quality 4

**Purpose.** A fork of Toraniko, a compact Polars implementation of a Barra-style factor model, extended with a full implementation, audit tests and a report for the 101 formulaic alphas of Kakushadze (2016).

**Factor model** (`toraniko/model.py`, 147 lines). For each date it runs a weighted least squares with weights √mcap as a proxy for inverse idiosyncratic variance:
1. Regress returns on `[1, sector dummies]` under the constraint that sector factor returns sum to zero. This is implemented by a change of variables: the last sector equals minus the sum of the others. The intercept is the market factor, and the market is spanned by sectors.
2. Regress styles separately, either on the sector residuals (`residualize_styles=True`) or on the raw returns.
3. Residual = sector residual − styles·style returns.

Styles (`styles.py`) are momentum, size and value, each winsorized and cross-sectionally standardised. Math helpers (`math.py`) cover `center_xsection`, `norm_xsection`, `winsorize_xsection` and `exp_weights`.

*Correctness issues to fix if we port it:*
- **Two-step instead of joint estimation.** Regressing styles on sector residuals is not equivalent to a joint WLS unless styles are orthogonal to sectors, which they never are (value tilts to financials and energy, size to utilities). Barra-style models estimate market, sector and style together in one constrained WLS. The two-step result attributes too much to sectors.
- **Inconsistent residuals.** When `residualize_styles=False` the style returns are fitted on raw returns, but the residual is still computed from the sector residuals. That residual is not the residual of any single model.
- **Returns are winsorized before estimation, and residuals come from the winsorized returns.** Specific-risk estimates built on these residuals understate tails exactly where specific risk matters.
- **No covariance layer.** The model outputs factor returns and residuals only: no factor covariance, specific variance or Σ = BFBᵀ + D, and no bias statistics. It is a factor-return estimator, not yet a risk model.
- The momentum style multiplies each lagged return by its exponential weight and then compounds (`weighted_cumprod`). That is neither a weighted sum of log returns nor a compounded return. The lag and causality are fine, but the score's meaning is muddled.

**Alpha101** (`toraniko/alpha101.py`, 831 lines; tests in `tests/test_alpha101.py`). This is the best Alpha101 implementation I have seen in open source because the **operator semantics are pinned by tests**:
- fractional windows are floored as in paper A.1 (`_window`);
- `rank` is average-tie percentile over valid names;
- `ts_rank` is normalised like `rank`, which formulas 35, 68 and 86 need because they compare it with ranks;
- `decay_linear` gives the newest observation the largest weight;
- the rolling correlation of a zero-variance window is defined as 0 rather than NaN, so nested formulas do not vanish;
- `adv` uses share volume consistently;
- `indneutralize` is group demeaning;
- an explicit `_NEUTRALIZED_ALPHAS` manifest lists which of the 18 formulas need sector, industry or subindustry classification, and a test checks that the manifest covers every paper formula;
- conditional alphas propagate NaN through `_if_else` until warm-up completes.

Formulas I spot-checked (1, 2, 5, 9, 12, 19, 21) match the paper.

**Report** (`alpha101_report.py`, `reports/full_market/`). Over a current S&P 1500 snapshot from 2023 to 2026, before costs: median Sharpe 0.52, maximum 2.12 (Alpha21), 74 of 101 alphas positive, median rank IC 0.004, mean pairwise return correlation 0.19. The paper's reported median Sharpe is 2.2. The README is commendably honest about the gaps.

*Red flags in the evaluation:*
- (a) **The timing convention is close-to-close.** The signal uses close *t* and earns the close *t* → close *t+1* return (`shift(-1)` of `asset_returns`), which implicitly trades at the same close the signal reads. Under our next-open convention several high-turnover reversal alphas would lose a material share of their edge. SPEC-03 already records the identical bug class (`test_ic_decay_uses_execution_convention_no_lookahead`).
- (b) **VWAP is proxied by (H+L+C)/3.** About 40 formulas use VWAP, so they partly become functions of the close.
- (c) Current constituents give survivorship bias, and **current GICS** is applied to history for the neutralisation.
- (d) Missing next-day returns are realised as 0, which hides delisting losses.
- (e) Everything is before costs, while turnover is high (paper Figure 4).

Treat the Sharpe table as an upper bound.

### 2.3 skills (ML4T agent skills) — quality 4

**Purpose.** 61 `SKILL.md` files, organised by category (concepts, data, features, validation, backtest, portfolio, production, advanced-ai). Each has a "WRONG / CORRECT" code pair, guardrails, a pointer to the production `ml4t-*` API and a checklist. Validated by `scripts/validate_skills.py` and `tests/`.

**Best ideas.**
- `workflows/factor-research/SKILL.md`, a five-gate factor triage:
  - significance: HAC t > 2;
  - stability: the same sign in every subperiod;
  - decay: half-life > 2× the rebalance interval;
  - **uniqueness: rank correlation with existing factors < 0.7**;
  - **capacity: turnover-implied traded volume at target AUM**.

  Our G1 covers significance, sign consistency, decay and the break-even turnover proxy, but has **no uniqueness gate and no capacity gate**.
- Guardrails we lack as automatic flags:
  - daily cross-sectional equity IC > 0.10 should trigger a leakage investigation (`factor-research`, `feature-selection`);
  - **non-decaying IC across horizons is a leakage sign** (`feature-validation`);
  - a feature selected in only 1 of 5 folds is noise (`feature-selection`);
  - HHI > 0.10 means effective N < 10, i.e. concentrated (`exposure-analysis`);
  - post-purge training size should stay above 60% (`cpcv`);
  - "never report the best fold".
- `concepts/data-leakage`: a full-sample `fit_transform` before the split, or `SelectKBest` / mutual information on the full sample, is leakage. These can be grep-able lint rules.
- `advanced-ai/research-operator`: an agent loop must have a negative-result path and record which skills were read. This is useful for our future LLM layer.

**Red flags.** The snippets are teaching code. For example, the "CORRECT" factor-research snippet uses a simple t-statistic with "use HAC for production" deferred to the library, and a two-halves stability test is weak. The skills also sell courses (an "offerings" block in the README). The content itself is sound and consistent with our docs.

### 2.4 packt-workshop — quality 4

**Purpose.** A Colab-ready ETF version of the ML4T pipeline: data and eligibility, features and labels, model training, a cost-aware backtest, and a frozen multi-agent forecast trace.

**Best ideas.**
- `data/eligibility.csv`: a per-(symbol, year) PIT eligibility table, applied before any feature is built. The reference keeps 84.2% of rows.
- `docs/coding_agent_brief.md` names the leak-prone lines (PIT filter, shift direction, `label_horizon` in **both** the splitter and the HAC correction). It also reports that on this dataset the **naive IC t-stat is 3.02 while the HAC t is 0.94**. This is the single most persuasive datum in the group for making the naive-versus-HAC comparison a mandatory part of the report.
- Mandatory stop-and-show checkpoints before the label and evaluation steps, the two places a bug produces a good-looking wrong number.
- The agent trace (`data/research_agent_trace.json`) holds provenance, agents, aggregation, debate, supervisor and the final probability. The walkthrough explicitly warns not to present its synthetic calibration numbers as real accuracy. That is a good honesty pattern.

**Red flags.** None material. It is small by design.

### 2.5 volatility-forecasting — quality 3

**Purpose.** Paper code for a horse race of seven 5-day-ahead S&P 500 realised-volatility forecasters (GARCH, EGARCH, GJR, HAR-RV, LightGBM, XGBoost, an equal-weight ensemble), with an out-of-sample period from 2022 to 2025 (980 days).

**Best ideas (methodology).**
- QLIKE as the primary loss, alongside RMSE and Mincer-Zarnowitz R². QLIKE is robust to noise in the realised-variance proxy, which is why it is the right primary loss.
- `code/05_dm_tests.py`: Diebold-Mariano on loss differentials with Newey-West SE at bandwidth h−1.
- `results/mcs_spa_results.json`: Hansen's Model Confidence Set at 90% and 95% (t_max statistic, 2,000 bootstraps) and SPA against HAR. At 95% the MCS eliminates nothing, which is an honest conclusion that the models are indistinguishable.
- Subperiod and regime reporting reveals a **ranking reversal**: GARCH-family models win in high-volatility 2022 and trees win in calmer 2023–25. The ensemble's full-sample edge over GJR is not significant (DM p = 0.90).

**Red flags.**
- **Label leakage at every refit.** In `03_run_core_models.py`, `fit_trees` and `fit_har` train on `df[:batch.index[0]]`. The target `rv_5d_fwd` at the last five training rows uses squared returns that fall inside the first test days, and there is no purge.
- Early stopping uses a fixed validation window (`TRAIN_END:VAL_END`) that is *inside* the expanding training set at later refits, so early stopping is effectively in-sample.
- The HAR "daily" component is `rv_5d.shift(1)`, a 5-day RV, not daily RV. This is nonstandard HAR, which may explain HAR finishing last.
- NaN and inf are zero-filled in targets (`np.nan_to_num(..., nan=0)`), which biases the loss.

Conclusion: adopt the *evaluation harness*, not the conclusion that trees win.

### 2.6 quantopian_research_public — quality 3 (historical)

**Purpose.** About 50 lecture notebooks (Factor_Based_Risk_Management, Factor_Risk_Exposure, Fundamental_Factor_Models, Estimating_Covariance_Matrices, p-Hacking_and_Multiple_Comparisons_Bias, Position_Concentration_Risk, Market_Impact_Model, Universe_Selection, …) and algorithm templates.

**Best idea.** `template_algorithms/long_short_equity_template.py`. It ranks a combined factor and calls `opt.MaximizeAlpha` subject to `MaxGrossExposure(1.0)`, `DollarNeutral()`, `RiskModelExposure(risk_loadings)` (default bounds on 11 sectors and 5 styles: momentum, size, value, short-term reversal, volatility) and `PositionConcentration` bounds. This is the canonical "alpha in, risk-model-constrained weights out" pattern our allocator layer lacks. `research/capacity_analysis.ipynb` sweeps capital base (1e3 to 1e7) under volume-share slippage to locate a capacity knee.

**Red flags.** Python 2 and the dead Quantopian APIs mean none of it is runnable. Use it as a conceptual reference only.

### 2.7 Hands-on-Financial-Trading-with-Python-2e — quality 3

Our docs already cite this book (ch7–11, 17). New in the code:
- `FINAL/chapter13/B37124_13_04_hybrid_asset_allocation.ipynb` treats a **canary regime filter as a binary classifier**. It shows the canary's accuracy (0.642) *loses* to the do-nothing always-risk-on baseline (0.665). It then weighs months by payoff: average caught bad month −4.81% against missed bad month −3.36%. It walks crisis windows one by one, and measures whipsaw through spell length (34 switches, mean spell 7.4 months). This is exactly the evaluation our `risk_appetite` and Bernut regime overlays should pass.
- `chapter15/…ml_in_practice.ipynb`: a knockout gate in action. RF AUC 0.7835 against logistic 0.7810 on 73 test events, so the linear model is kept.

Red flags: single-asset, monthly, and small-sample event problems. These are teaching examples.

### 2.8 Research-Workflow — quality 3

A Claude-driven template for an academic research pipeline. `CLAUDE.md` holds the **break-the-glass rule**: before changing the project's I/O graph, pipeline order, research parameters or the agent's own instructions, stop and ask. Other rules: all execution goes through `run_all.sh` with timestamped logs, which must be read after every run. `.claude/commands/check.md` is a two-phase integrity audit (every pipeline script and input exists, parameters match the README; every manuscript figure resolves and has no orphans). Session handoff logs have required sections. This maps directly onto our future agent layer and onto a `quantfund check` CLI. Red flag: the handoff log records adding *global* git allow-rules to the user's settings, a permission widening we should not copy.

### 2.9 alpha-skills — quality 2

LLM skills for mining, evaluating, registering, monitoring and retiring factors, wrapped in marketing ("Hiring a quant researcher costs $300K/year. This one is free…"). Flaws:
- `alpha-mine` screens 50 or more generated candidates on IC over the full sample with **no hold-out and no multiple-testing correction**.
- `compute_forward_returns` in `alpha-evaluate` enters at close *t* for a signal computed at close *t*.
- `alpha-autopilot` auto-retires a factor after two consecutive ALERT checks without human sign-off. It does at least pause if more than 50% would be retired.

One useful idea: the optional `qtype` linter rules. QT001 flags a negative `.shift()` literal, QT002 future-function names, QT003 universes missing delisted or suspended filters, QT004 `.merge()` without explicit keys, QT005 `pct_change` assigned to `forward_*` / `target`. Also useful: the decay ratio (rolling ICIR ÷ registered ICIR) as a monitor statistic.

### 2.10 b70-optimization-lab — quality 2 (off-topic)

An Intel GPU LLM-inference benchmark lab with about 29k files, mostly experiment logs; not finance. Transferable process ideas:
- **Evidence levels on every claim**: community-reported, lab-tested, lab-verified, matching-hardware verified, invalid, superseded (`docs/contribution-verification.md`).
- A JSON claim record with a `history` array, so corrections are appended rather than overwritten (`claims/*.json`).
- "Gate correctness first, then compare performance": a speed result that changes the quality class is not comparable.

These carry over directly to strategy results: the speed result corresponds to Sharpe, and the quality gate to leakage and forensics checks.

### 2.11 Python-for-Algorithmic-Trading-Cookbook-2e — quality 2

Recipes on OpenBB data, ArcticDB versioned storage (`05a_create_bias_free_historical_datasets`: write, append, update, read `as_of=version`), PCA latent factors, FF regressions, VectorBT walk-forward, Zipline factor pipelines, Alphalens and Pyfolio, and IB live trading. Our docs already cite it (ch3, ch12–14). Red flags: hand-picked 8-stock universes, and a symbol filter based on full-history observation count, which is survivorship and look-ahead. Nothing new for us beyond confirming the versioned-store approach.

### 2.12 quant-lab-alpha — quality 2

A Tkinter desktop app for FF5 regressions (static and rolling), Ledoit-Wolf Markowitz, and a block bootstrap of wealth paths with geometric block lengths (`simulations/bootstrap.py`, `rng.geometric(1/avg_block)`, i.e. a stationary bootstrap) plus withdrawal strategies. It calls itself "institutional-grade" with no tests and has committed `__pycache__`. Skip.

### 2.13 Quant-Research — quality 1

Five toy scripts. `XGBoost/XGBoost.py` uses a single 80/20 split with no purge for a multi-day `shift(-forecast_out)` target, on one ticker. `Hawkes-engine` is a correct but standard exponential-kernel MLE. Skip.

### 2.14 Quant-Science — quality 1

A Docker quant-stack image plus one VectorBT notebook. It picks the argmax-Sharpe MA pair per in-sample split and reports the out-of-sample result, with no deflation and on a single ticker. The repo also commits a small `.env` file (51 bytes, which I did not open), a hygiene flag. Skip.

---

## 3. Proposals for our system (ranked)

Ranking is by expected improvement in risk-adjusted return or robustness per unit of effort. Items 1–3 are cheap correctness and research-gate fixes. Item 4 is the main new SPEC.

### P1. Fix the label-overlap interval in `uniqueness_weights` (and add `effective_sample_size`) — S

- **Rationale.** A label at bar *i* with end *e* consumes the returns over (i, e], not over [i, e]. Our implementation (`src/quantfund/labels/__init__.py`, `uniqueness_weights`) adds concurrency on `conc[s : e + 1]`, the closed interval that includes the anchor bar. Consecutive 1-day labels then appear to overlap, and their weights come out at 0.5 instead of 1. For horizon *h* the mean weight is about 1/(h+1) instead of 1/h. Effects: sample weights are biased, labels look less unique than they are, and any N_eff used for SE or PSR is too small. ML4T documents exactly this trap (`case_studies/utils/label_diagnostics.py`, `effective_sample_size` docstring). Our AC-02.7.1 test probably passes only because it uses labels with gaps.
- **Where.** L2 `labels`, SPEC-02 §02.7.
- **Interface.** `uniqueness_weights(t_end) -> Series`, with concurrency accumulated over `(start, end]`. New `effective_sample_size(t_end) -> float` (sum of weights).
- **Acceptance.** AC-02.7.2: 1-day forward labels on a gapless grid give every weight = 1 and N_eff = N. AC-02.7.3: a fixed horizon *h* gives interior mean weight → 1/h within 1%. AC-02.7.4: back-to-back non-overlapping labels (next start = previous end) give weights of 1.
- **Dependencies.** None. **Risks.** Changes GBM sample weights, so existing ledger results are not comparable; record a family version bump.

### P2. G1 triage extensions: uniqueness, capacity, leakage tripwires, naive-vs-HAC — S

- **Rationale.** Several cheap checks catch most false discoveries before any backtest runs.
  - A factor with ρ > 0.7 to an existing one adds little breadth (IR ≈ IC·√BR only counts *independent* bets).
  - A factor with no capacity cannot scale.
  - Implausibly high or non-decaying IC is far more often a bug than alpha.
  - The packt workshop shows naive t = 3.02 against HAC t = 0.94 on the same data; one alone misleads.
- **Source.** skills (`workflows/factor-research`, `features/feature-validation`, `features/feature-selection`), packt-workshop (`docs/coding_agent_brief.md`).
- **Where.** `research.ic`, `research.forensics`, doc 04 G1, SPEC-03 §03.1/03.5.
- **Interface.**
  ```python
  def factor_uniqueness(score: pd.DataFrame, library: dict[str, pd.DataFrame]) -> pd.Series  # mean per-date rank corr vs each
  def capacity_estimate(weights: pd.DataFrame, adv_usd: pd.DataFrame, nav: float, max_pct_adv: float = 0.05) -> float  # max NAV
  def ic_tripwires(ic_by_h: pd.Series, mean_ic: float) -> list[Flag]  # IC>0.10 ERROR; IC(h_max) >= 0.9*IC(h_min) WARN 'non_decaying_ic'
  ic_summary(...) -> {..., "t_naive", "t_hac", "hac_inflation" = t_naive/t_hac}
  ```
- **Acceptance.**
  - A duplicate of a library factor gives uniqueness ≈ 1 and fails G1 when the threshold is 0.7.
  - A synthetic leaked feature (fwd return plus noise) trips both `ic_high` and `non_decaying_ic`.
  - On AR(1) IC with ρ = 0.8 the tearsheet shows `hac_inflation` > 2.
- **Effort.** S. **Risks.** A fixed 0.7 threshold can reject a useful orthogonalised variant; allow an override justified in writing in prereg.

### P3. Static look-ahead and leakage linter in CI — S

- **Rationale.** Most look-ahead bugs are syntactic, and an AST scan costs nothing per commit. Our FEAT-CAUSAL property test catches violations only for *registered* features, while research scripts and notebooks escape it.
- **Source.** alpha-skills qtype rules (QT001–QT005), skills `concepts/data-leakage` guardrails.
- **Where.** New `quantfund/devtools/leaklint.py`, a pre-commit and CI hook; run against `src/` and `research/` notebooks (source cells).
- **Rules.**
  - `shift(-k)` outside `labels/`;
  - `rolling(..., center=True)`;
  - `bfill` / `fillna(method="bfill")` on features;
  - `fit` / `fit_transform` / `SelectKBest` / `mutual_info_*` called outside a `models.preprocessing` split-aware wrapper;
  - `.merge` / `.join` without `on=`;
  - `pct_change` assigned to a name matching `fwd|forward|target|label` outside `labels/`;
  - `resample(...).last()` used on intraday-to-daily without `available_at`.
- **Interface.** `leaklint(paths) -> list[LintFinding(rule, file, line, severity)]`, plus CLI `quantfund lint --leak`.
- **Acceptance.** A seeded fixture with each pattern yields exactly one finding per rule. The current `src/` has zero ERRORs, or every exemption is annotated `# leaklint: allow <rule> <reason>`.
- **Risks.** False positives on legitimate label code; scope by module plus inline allow comments.

### P4. SPEC-08 Factor risk model (`risk.factor_model`) — L

- **Rationale.** Our risk layer has sample, EWMA and Ledoit-Wolf covariances, which are unstable at N ≈ hundreds of names. Our exposures are limited to beta and sector net. A structural model Σ = B F Bᵀ + D does four things:
  - It cuts the estimation dimension from N(N+1)/2 to K(K+1)/2 + N, so the covariance is better conditioned and the MVO-LW and ERC allocators become more stable.
  - It lets us **neutralise unintended bets**. Cross-sectional alpha that is really unpriced size or momentum exposure is beta, not edge, and disappears in regime turns.
  - It enables risk attribution and factor stress tests.
  - It gives residual returns, which are the correct target for "pure alpha" research.
- **Source.** toraniko-alpha101 (`toraniko/model.py`, `styles.py`, `math.py`), with the fixes in §2.2; Quantopian lectures and template (sector + 5 styles); ML4T `factor_attribution.py`.
- **Where.** L5 risk (new `risk/factor_model.py`), consumed by L4 allocators/constraints and research. New **SPEC-08**. Requires P5 (data).
- **Design.**
  1. *Exposures* `B_t` (N × K), all computed from data ≤ t:
     - market = 1;
     - sector dummies (PIT classification);
     - styles: size = log mcap, momentum = 12-1 log-return sum (our `features.momentum`), short-term reversal = −21d return, volatility = 63d EWMA vol, liquidity = log ADV, beta = 252d shifted beta, value optional when fundamentals exist.
     - Each style is winsorized (1/99 percentile), standardised with **cap-weighted mean and equal-weighted std** so the cap-weighted market has zero style exposure, then optionally orthogonalised to size.
  2. *Factor returns* `f_{t+1}`: a **single joint WLS** of open-to-open returns over (t+1, t+2] on `B_t` (our execution convention), weights = √mcap (or 1/σ̂²_spec once available), with the sector sum-to-zero constraint applied as toraniko's change of variables. Use Huber or winsorized returns for *estimation only*; compute residuals ε from **raw** returns.
  3. *Factor covariance* F: EWMA (half-life 90d for vol, 480d for correlation), Newey-West lag 2, optional eigenfactor adjustment later.
  4. *Specific risk* D: EWMA of ε², shrunk (Bayesian) towards the mean of the name's size decile; floor at the 5th percentile.
  5. *Diagnostics*:
     - **bias statistic** b = std(r_p,t / σ̂_p,t−1) over rolling 12m for random and optimised portfolios (target 0.8–1.2);
     - factor-return t-stats;
     - R² per date;
     - VIF of exposures.
- **Interface.**
  ```python
  @dataclass(frozen=True)
  class FactorModelConfig:
      styles: tuple[str, ...] = ("size","momentum","reversal","volatility","liquidity","beta")
      weight: Literal["sqrt_mcap","inv_spec_var"] = "sqrt_mcap"
      winsor: float = 0.01
      hl_vol: int = 90; hl_corr: int = 480; nw_lags: int = 2
  def style_exposures(panel: Panel, asof: pd.Timestamp, cfg) -> pd.DataFrame            # N×K, PIT
  def estimate_factor_returns(panel: Panel, cfg) -> tuple[pd.DataFrame, pd.DataFrame]    # f[date×K], eps[date×symbol]
  @dataclass
  class RiskModel:
      B: pd.DataFrame; F: pd.DataFrame; D: pd.Series; asof: pd.Timestamp
      def cov(self) -> pd.DataFrame                    # B F Bᵀ + diag(D)
      def exposures(self, w: pd.Series) -> pd.Series   # Bᵀw
      def risk_decomp(self, w) -> dict                 # factor vs specific variance, per-factor contribution
  def build_risk_model(panel: Panel, asof, cfg) -> RiskModel
  def bias_statistic(returns: pd.Series, pred_vol: pd.Series, window=252) -> pd.Series
  ```
- **Acceptance.**
  - AC-08.1: on synthetic data generated from known B and f with noise, estimated f correlates > 0.95 with the true f, and sector returns satisfy Σ sector = 0 to 1e-10.
  - AC-08.2: residuals are WLS-orthogonal to every exposure column (|Bᵀ W ε| < 1e-8).
  - AC-08.3: `cov()` is PSD and is positive definite whenever specific variance is greater than zero.
  - AC-08.4: FEAT-CAUSAL holds for exposures: subset recompute equals the full run.
  - AC-08.5: on synthetic data, the OOS bias statistic for 100 random portfolios has median within [0.9, 1.1].
  - AC-08.6: the MVO-LW allocator with the factor-model Σ has lower realised OOS vol than with the sample Σ on the synthetic regime generator (knockout test, doc 04 G2).
- **Effort.** L (≈ 1.5–2k LOC with tests). **Dependencies.** P5; synthetic generator must emit factor structure (sectors and style loadings).
- **Risks.**
  - Without fundamentals there is no value or quality style, so the model will under-explain returns. Document the factor set's coverage.
  - Small universes (< 100 names) make sector factors noisy; merge small sectors (minimum 10 names) or drop to market + styles.
  - Collinearity between beta and volatility; monitor VIF and orthogonalise.

### P5. SPEC-01 extension: PIT classifications and shares/market cap — M

- **Rationale.** Neutralisation and risk models are only as good as the classification history. toraniko-alpha101's use of *current* GICS for 2023–26 is look-ahead: reclassifications such as the 2018 Communication Services and 2023 IT/Financials moves leak future knowledge. C1 currently has no sector, industry or market cap.
- **Where.** L1 data. New contract **C1b Reference** (long table) plus a validator and an adapter for CSV/yfinance (current-snapshot only, flagged `pit_quality="snapshot"`).
- **Schema.** `reference(date_from, date_to, symbol, field ∈ {sector, industry, subindustry, shares_out, country}, value, available_at, source, pit_quality ∈ {pit, snapshot, synthetic})`. `Panel.as_of(t)` joins `market_cap = close × shares_out` with the record valid at t. Add `eligibility(symbol, date_from, date_to)` as in the packt `eligibility.csv`.
- **Acceptance.**
  - AC-01.x: `as_of(t)` never returns a classification whose `available_at` > t.
  - Snapshot-quality data emits a WARN in forensics and blocks G4 promotion for strategies that neutralise on it, unless they are waived in prereg.
- **Risks.** Free PIT classification data barely exists. Be honest in reports through the `pit_quality` flag.

### P6. Neutralisation and attribution research gate (G2b) — M

- **Rationale.** A strategy whose return is explained by size, momentum or market beta is cheaply replicable and dies in factor drawdowns. Requiring residual alpha raises the expected *incremental* Sharpe of what we promote. A placebo benchmark separates skill from universe composition, since random top-k portfolios from the same universe share its tilts.
- **Source.** ML4T `utils/factor_attribution.py` (HAC regressions, rolling exposures, block-bootstrap CIs, `run_placebo_benchmark`); Quantopian `RiskModelExposure`; toraniko `indneutralize`.
- **Where.** `research.attribution` (new), doc 04 G2/G3, `portfolio.constraints` (new factor-exposure bounds).
- **Interface.**
  ```python
  def neutralize(scores: pd.DataFrame, rm: Callable[[Timestamp], RiskModel], factors: Sequence[str]) -> pd.DataFrame  # per-date WLS residual
  def residual_ic(scores, fwd, rm, factors) -> pd.Series
  def attribute(returns: pd.Series, factor_returns: pd.DataFrame, hac_lags=5) -> AttributionResult  # alpha, betas, t, R², rolling
  def placebo(universe_returns: pd.DataFrame, top_k: int, n_sims=500, long_short=True, seed=0) -> pd.DataFrame  # dist. of Sharpe & betas
  class FactorExposureBounds(BaseModel): bounds: dict[str, tuple[float, float]]  # in σ units of exposure, e.g. size: (-0.2, 0.2)
  ```
- **Gate.**
  - residual IC t_HAC ≥ 2, or residual IC ≥ 50% of raw IC;
  - strategy alpha t_HAC ≥ 2 against the risk-model factors;
  - strategy Sharpe above the 95th percentile of the placebo distribution;
  - |style exposure| within bounds in at least 95% of rebalances.
- **Acceptance.** On a synthetic strategy that is pure size exposure, residual IC ≈ 0 and the gate fails. On synthetic idiosyncratic alpha, the gate passes. The placebo is reproducible from its seed.
- **Effort.** M. **Dependencies.** P4, P5. **Risks.** Over-neutralising strips *intended* exposures (a momentum strategy has momentum exposure). The prereg must declare which factors are the intended edge and exclude them from neutralisation.

### P7. Correlation-aware selection-bias suite: effective K, PBO, reality check, autocorrelated Sharpe SE — M

- **Rationale.** The DSR's expected maximum Sharpe grows with the number of *independent* trials. Raw ledger counts overstate K for correlated variants: 20 ridge α values are about 2 effective trials, which makes the DSR too harsh. Unrelated families are under-counted if they are pooled wrongly. PBO (CSCV) measures directly how often the in-sample winner falls below the out-of-sample median. White's RC and Hansen's SPA answer whether *any* of K beats the benchmark with family-wise control. Daily strategy returns are autocorrelated (overlapping holds), so the iid Sharpe SE is too small.
- **Source.** ML4T `case_studies/utils/uncertainty.py` (`_sharpe_se_lo`, `compute_reality_check`, deprecation of raw-K) and `cohort_metrics.py` (raw, MP and ER effective K; RAS; PBO via CSCV; degenerate trials excluded); volatility-forecasting (MCS/SPA usage).
- **Where.** `research.stats` (SPEC-03 §03.3); `research.ledger` must store per-trial daily OOS return series (Parquet, keyed by trial_id) so cohorts can be recomputed.
- **Interface.**
  ```python
  def effective_trials(R: pd.DataFrame, method: Literal["eigen_entropy","marchenko_pastur"]="eigen_entropy") -> float
      # ER: exp(entropy of normalized eigenvalues of corr(R)); MP: count eigenvalues above λ+ = (1+√(K/T))²
  def deflated_sharpe(r, n_trials: float, var_sr_trials) -> float         # accepts fractional effective K
  def pbo_cscv(perf_matrix: pd.DataFrame, n_splits: int = 16) -> dict      # {pbo, logit_dist, perf_degradation_slope}
  def whites_reality_check(R_strats: pd.DataFrame, r_bench: pd.Series, block: int, n_boot=2000, seed=0) -> dict
  def hansen_spa(...) -> dict
  def sharpe_se(r, autocorr=True) -> float                                  # adds ρ1 term to the Mertens/Lo variance
  def cohort_report(ledger: Ledger, family: str) -> CohortMetrics          # raw/ER/MP K, DSR each, PBO, RC p
  ```
- **G3 change.** DSR uses ER-effective K, and the report always shows raw K alongside. Add **PBO ≤ 0.25** and RC p ≤ 0.10 to G3.
- **Acceptance.**
  - K identical return series give ER K = 1.
  - K independent noise series give ER K ≈ K (±10%).
  - PBO on pure-noise variants ≈ 0.5 (±0.1, 200 variants).
  - PBO on one planted true signal among noise < 0.1.
  - The RC p-value is uniform-ish under the null (KS test over 200 seeds).
  - `sharpe_se(autocorr=True)` > the iid SE for AR(1) ρ = 0.3 returns.
- **Effort.** M. **Dependencies.** Ledger return storage. **Risks.** Effective K can be gamed by adding highly correlated junk variants. Keep raw K visible and compute K per *family* declared in prereg.

### P8. Research lifecycle lock and candidate sets (experiment tracking v1) — M

- **Rationale.** Doc 04 G4 says the holdout is "run exactly once", but nothing in code enforces it. The commonest real overfitting path is human: peek at the holdout, tweak, and rerun. A code-enforced state machine raises the probability that promoted strategies are real, at near-zero runtime cost. Requiring that the lock pick the preregistered metric's argmax over a *declared* candidate set removes cherry-picking. Requiring protocol compatibility removes apples-to-oranges comparisons, such as different cost models or universes.
- **Source.** ML4T `case_studies/research/lifecycle.py`, `comparison.py`, `contracts.py`, `decisions.py`; b70 evidence levels and append-only history.
- **Where.** `research.lifecycle` (new) on top of `research.ledger` (SPEC-03 §03.4). Promotion gate reads it, and `live.preflight` refuses a strategy whose lock state is not `HOLDOUT_PASSED`.
- **Interface.**
  ```python
  class Stage(StrEnum): DEVELOPMENT="DEVELOPMENT"; LOCKED="LOCKED"; HOLDOUT_PASSED="HOLDOUT_PASSED"; HOLDOUT_FAILED="HOLDOUT_FAILED"
  @dataclass(frozen=True)
  class CandidateSet: set_id: str; family: str; trial_ids: tuple[str, ...]; protocol: dict; comparable_fields: frozenset[str]
      @classmethod
      def create(cls, ledger, trial_ids, comparable_fields=frozenset()) -> "CandidateSet"  # raises on protocol mismatch / non-dev split / incomplete
  @dataclass(frozen=True)
  class ResearchLock: lock_id: str; candidate_set_id: str; selected_trial: str; metric: str
      code_rev: str; config_hash: str; data_hash: str; holdout_window: tuple[date, date]; prereg_hash: str
  class Lifecycle:
      def lock(self, cs: CandidateSet, metric: str = "dsr") -> ResearchLock     # must select argmax(metric); one lock per family
      def run_holdout(self, lock_id: str, fn: Callable[[ResearchLock], dict]) -> HoldoutResult  # refuses 2nd call; verifies git rev/config/data hashes
      def state(self, family: str) -> Stage
  ```
  Protocol fields: universe hash, label definition, CV spec, cost model, decision/exec convention, date window. `comparable_fields` defaults to model hyperparameters only.
  Evidence label on every tearsheet: `synthetic | dev_backtest | holdout | shadow | canary | live`, plus an append-only `history`.
- **Acceptance.**
  - Locking a non-argmax trial raises.
  - A second `run_holdout` raises, even after a process restart (SQLite or JSONL persistence).
  - A dirty working tree or a changed config hash at holdout time raises.
  - A candidate set mixing cost models raises unless `cost_model` is declared comparable.
  - The holdout window must not overlap any dev fold (checked against stored CV specs).
- **Effort.** M (≈ 500 LOC). **Dependencies.** Ledger; `core.hashing`.
- **Risks.**
  - Rigidity can push people to bypass the tool. Provide a `preview` tier, which can never be locked, for exploratory runs.
  - "Argmax of the metric" encourages picking the noisiest high-variance candidate. Use DSR or a plateau-centre rule (doc 04 G3) as the lock metric rather than raw Sharpe.

### P9. Spec-hash artifact lineage (feature, label, prediction, backtest) — M

- **Rationale.** Reproducibility and invalidation. ML4T's `setup.yaml` states that changing initial cash, share type or allocator lookback invalidates every backtest hash. Our ledger stores `config_hash` per trial but not the lineage of intermediate artifacts. Stale cached predictions silently mixed with new labels are a classic source of phantom alpha.
- **Source.** ML4T `case_studies/utils/registry/specs.py` (canonical JSON + `compute_hash`, `project_training_identity`), `decisions.py` (clean-replay digest check); Hands-on `RELEASE_MANIFEST.json` (sha256 per data file).
- **Where.** `core.hashing` + `research.artifacts` (new), stored in DuckDB tables next to the data store.
- **Interface.**
  ```python
  def spec_hash(spec: Mapping) -> str           # canonical JSON (sorted keys, float repr normalised) → sha256[:16]
  @dataclass(frozen=True)
  class Artifact: kind: Literal["features","labels","predictions","backtest"]; spec_hash: str; parents: tuple[str, ...]
      data_hash: str; code_rev: str; tier: Literal["canonical","preview"]; path: Path
  class ArtifactStore:
      def put(self, kind, spec, frame, parents) -> Artifact     # idempotent; conflict if same spec_hash, different data_hash
      def get(self, spec_hash) -> pd.DataFrame                    # verifies data_hash on read
      def lineage(self, spec_hash) -> list[Artifact]
  ```
- **Acceptance.**
  - The same spec gives the same hash across processes and dict orderings.
  - A modified parent forces a new child hash.
  - Reading a tampered Parquet raises on digest mismatch.
  - Ledger trials reference a prediction artifact hash.
- **Effort.** M. **Risks.** Hash churn from irrelevant fields such as log level; define an explicit identity projection per kind.

### P10. Forecast-evaluation harness (vol forecasting horse race) — M

- **Rationale.** Vol forecasts drive our vol-target overlay, inverse-vol and ERC allocators, triple-barrier widths and the risk model's specific risk. Choosing an estimator by eyeballing is a hidden degree of freedom. A proper harness (QLIKE, DM-HAC, MCS, regime splits, purged refits) picks the simplest estimator that is statistically indistinguishable from the best. The paper's own result (no significant ensemble edge over GJR, and a regime ranking reversal) suggests the answer will often be "EWMA or HAR is enough", which is exactly what we want to verify rather than assume.
- **Source.** volatility-forecasting (`code/05_dm_tests.py`, `results/mcs_spa_results.json`, subperiod tables), with its leakage fixed.
- **Where.** `research.forecast_eval` (new); estimators in `features.volatility` (add HAR-RV on daily RV and optionally GARCH(1,1) behind the `arch` extra).
- **Interface.**
  ```python
  def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray           # rv/f − log(rv/f) − 1 (variances)
  def mz_regression(rv, f) -> dict                                  # α, β, R², Wald(α=0,β=1)
  def dm_test(loss_a, loss_b, h: int) -> dict                       # NW bandwidth h−1, HLN small-sample correction
  def model_confidence_set(losses: pd.DataFrame, alpha=0.1, block: int, n_boot=2000, seed=0) -> dict
  def horse_race(forecasters: dict[str, Callable], rv_target: pd.Series, cv: PurgedWalkForward,
                 regimes: pd.Series | None = None) -> HorseRaceReport
  ```
- **Rules.** Refits use `PurgedWalkForward` with purge = h (fixing the paper's boundary leak), early-stopping validation folds are carved from the *training* window only, and NaN targets are dropped, never zero-filled.
- **Acceptance.**
  - On simulated GARCH(1,1) the true model is in the 90% MCS in at least 90% of 100 seeds.
  - DM p-value is uniform under equal-accuracy simulations.
  - FEAT-CAUSAL holds for every forecaster.
  - A planted leak (unpurged 5d target) is detected by a test comparing purged and unpurged loss.
- **Effort.** M. **Risks.** RV proxy noise from daily data. Use range-based RV (Parkinson or Yang-Zhang from our estimators) as the proxy and say so.

### P11. Alpha101 operator library and a vetted subset — M

- **Rationale.** A formulaic-alpha vocabulary (rank, ts_rank, decay_linear, correlation, indneutralize, …) lets us express and test many price-volume ideas cheaply and identically in research and production. The value lies in the operators with pinned semantics, which toraniko provides, not in the 101 alphas. Those have median before-cost Sharpe ≈ 0.5 on modern data, pairwise correlation ≈ 0.2, high turnover and a close-to-close timing bias.
- **Source.** toraniko-alpha101 (`toraniko/alpha101.py`, `tests/test_alpha101.py`); alpha-skills `alpha-mine` (operator list) as a negative example of unrestricted mining.
- **Where.** `features.operators` (new, wide date × symbol pandas/NumPy), plus `features.alphas` holding a curated set registered in the strategy registry. Each alpha is a family in the ledger.
- **Interface.** `rank, ts_rank, delay, delta, ts_sum, sma, stddev, ts_min, ts_max, ts_argmax, ts_argmin, correlation, covariance, decay_linear, scale, signed_power, indneutralize(x, groups_pit)`, all `(DataFrame, window) -> DataFrame`. Each docstring cites the paper definition and states the convention: `ts_argmax` returns days since the max, 0 = today, documented because implementations differ. Vectorise via `rolling` rather than toraniko's O(T·w) Python loops.
- **Evaluation contract.** Every alpha is scored with our next-open execution convention and the sqrt-impact cost model. VWAP-based formulas are excluded unless real VWAP exists, or flagged `vwap_proxy=True`. Delay-0 formulas are shifted one day.
- **Acceptance.** The toraniko semantic tests are ported (paper floor rule, rank/ts_rank normalisation, zero-variance correlation = 0, decay weight ordering, adv units, group demeaning). FEAT-CAUSAL holds for every operator and alpha. A smoke test runs all included alphas through G1 on synthetic data with BH-FDR across the set.
- **Effort.** M. **Dependencies.** P5 for neutralised alphas; P2/P7 for multiple-testing hygiene. **Risks.** Turns the research loop into a factor zoo. Every alpha evaluated counts in K, and G0 still requires a mechanism.

### P12. Regime-overlay evaluation as a payoff-weighted classifier — S

- **Rationale.** `risk_appetite` and the Bernut regimes are binary or ternary gates on exposure. Evaluating them only through the equity curve hides that they may be worse than doing nothing, and that whipsaw costs are paid at every switch. The Hands-on canary analysis shows accuracy below the always-on baseline yet a possible value-add through asymmetric payoffs. That is the right decomposition.
- **Source.** Hands-on 2e `chapter13/B37124_13_04_hybrid_asset_allocation.ipynb`.
- **Where.** `research.report` (overlay section), SPEC-03 §03.6; G2 knockout test for overlays.
- **Interface.** `overlay_diagnostics(state: pd.Series, fwd_ret: pd.Series, cost_per_switch_bps: float) -> {confusion, precision_def, recall_def, accuracy, accuracy_always_on, mean_ret_caught_bad, mean_ret_missed_bad, mean_ret_missed_good, n_switches, mean_spell, switch_cost_drag, crisis_table}`.
- **Acceptance.** A random overlay with the same switch frequency is not distinguishable by payoff asymmetry (bootstrap CI covers 0). An oracle overlay shows recall = 1. The report prints the always-on baseline next to the overlay.
- **Effort.** S. **Risks.** Small samples of crises; label crisis tables as anecdotal.

### P13. Factor library registry and decay monitor (human-confirmed retirement) — S/M

- **Rationale.** Live alpha decays (crowding, publication). Monitoring the rolling ICIR of each live factor against its registered ICIR gives an early signal that is cheaper than waiting for P&L to cross the retire triggers in doc 04 G5.
- **Source.** alpha-skills (`alpha-library` SQLite registry, `alpha-monitor` decay ratio); our own drift × decay matrix.
- **Where.** `monitoring.factors` (new) plus a `factor` table in the ledger DB.
- **Interface.** `register_factor(name, family, spec_hash, registered_icir, horizon)`. `factor_health(name, ic_recent: pd.Series, window=126) -> Health(status ∈ {healthy, warning, alert}, decay_ratio, t_hac)`. The decay ratio is rolling ICIR ÷ registered ICIR. Warning when < 0.5; alert when the rolling ICIR is below 0 with t_HAC < −1.
- **Policy.** Alerts notify; status changes require a human ledger record. There is never auto-retirement (alpha-skills' autopilot is the anti-pattern).
- **Acceptance.** Synthetic IC with a regime break is flagged within 63 sessions of the break in at least 80% of seeds. Stationary IC gives a false-alert rate ≤ 5% per year.
- **Effort.** S/M. **Risks.** Rolling ICIR is noisy; use HAC t and require persistence over two consecutive checks.

### P14. Rebalance no-trade band and lot-rounding sanity — S

- **Rationale.** Trading small weight changes costs spread and impact with no expected-return benefit. A band such as |Δw| < 0.5% and notional < $100 reduces turnover at small cost to tracking. ML4T also records a real failure in which integer-share rounding at small NAV with high-priced names produced degenerate portfolios.
- **Source.** ML4T `case_studies/us_equities_panel/config/setup.yaml` (`min_weight_change`, `min_trade_value`; the 100k initial-cash incident).
- **Where.** `portfolio.constraints` / order generation (SPEC-05/06).
- **Interface.** `apply_no_trade_band(target: pd.Series, current: pd.Series, min_dw=0.005, min_notional=100, nav) -> pd.Series`. Add a forensics flag `lot_rounding_error`, raised when the realised-weight versus target-weight L1 gap exceeds 5% gross on any rebalance.
- **Acceptance.** Turnover falls monotonically as the band widens on synthetic data. A cost-grid report shows net Sharpe across the band values. NAV = 100k with $3,000-priced names triggers the flag.
- **Effort.** S. **Risks.** A band introduces drift from targets; the band size is itself a parameter and counts as a trial.

**Suggested sequencing.** P1 → P2 → P3 (one sprint, all S). Then P5 → P4 → P6 (the risk-model track, SPEC-08). P7 → P8 → P9 (governance track) can run in parallel. P10–P14 come opportunistically.

---

## 4. Do NOT adopt

| Item | Source | Why not |
|---|---|---|
| Auto-mining and auto-retiring factors ("autopilot") | alpha-skills `alpha-autopilot`, `alpha-mine` | Full-sample IC screens over 50+ generated candidates with no hold-out or FDR manufacture false discoveries. Auto-retirement without a human record breaks auditability. It contradicts doc 04 (preregistration, ledger-counted trials). |
| The Alpha101 set as a ready-made alpha source | toraniko-alpha101 report | Median before-cost Sharpe 0.52 under a close-to-close (same-bar) convention, survivorship, current GICS and a typical-price VWAP. After next-open fills and costs most of it is noise. Adopt the operators and test case by case. |
| Tree-model vol forecasts as the default | volatility-forecasting | Not significantly better than GJR-GARCH (DM p = 0.90). The evaluation leaks at refit boundaries and early-stops in-sample. Keep EWMA/Yang-Zhang until the P10 harness says otherwise. |
| Per-split argmax parameter optimisation reported as "walk-forward validated" | Quant-Science notebook, Cookbook VectorBT recipe | Optimising on every split without deflation is still selection on noise. Use the plateau centre plus DSR/PBO (doc 04 G3, P7). |
| Deep sequence models (LSTM, TSMixer, PatchTST, N-BEATS) as default model families | ML4T `case_studies/config/*` | ADR-4 stands: ridge baseline, GBM second. DL only through a knockout test with effective-K accounting; daily cross-sectional data rarely supports it. |
| The staged greedy sweep (top-10 → top-1) without cohort K accounting | ML4T `setup.yaml` sweep | Fine inside ML4T's cohort machinery, dangerous without it. If adopted, every stage's candidates count toward K. |
| LLM multi-agent debate forecasts as signals | packt-workshop trace, ML4T ch24 | No measured live calibration (the workshop says so). ADR-9 allows agents to propose only; any such signal must pass G1–G4 like any other. |
| Global permission widening for agent tooling | Research-Workflow handoff log | Widening permissions globally contradicts our fail-closed operations stance. Adopt the break-the-glass rule, not the permission change. |
| Misc.: ML4T's code volume; toraniko's two-step regression and close-to-close evaluation (see §2.2, P4, P11); toy/GUI repos; Prophet/ARIMA direction calls; ArcticDB | ML4T utils (42k LOC), toraniko, quant-lab-alpha, Quant-Research, Quant-Science, Hands-on ch12, Cookbook ch5 | Take ML4T's contracts, not its mass. The toraniko issues are fixed in our designs. The toy repos have no tests. Prophet gets a 50.1% walk-forward hit rate. ArcticDB duplicates our Parquet + DuckDB store (ADR-2). |

Note: most ML4T chapter notebooks and the `ml4t-*` library sources were missing from the clone (only their imports are visible), so library internals were not verified.
