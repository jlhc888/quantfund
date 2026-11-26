# Digest: *Hands-On Financial Trading with Python* (2nd ed., Cordell L. Tanny)

Scope: all 18 chapters, Appendices A–C, and the preface were read. Code in the source was mostly not part of the text dump, so this digest covers the prose, tables and printed results. All content is paraphrased. Numbers are the book's own backtest results, given as reference points and not as claims about live performance.

---

## 1. Book thesis in 5 bullets

1. **Process beats cleverness.** Every strategy goes through the same pipeline: hypothesis → data → EDA → preparation → noise filtering → signal/weights → evaluation → backtest → OOS/WFA → forensic audit → deployment. A repeatable process matters more than any one model or indicator.
2. **Assume every backtest is flawed until shown otherwise.** Lookahead bias (the book's "cardinal sin"), survivorship, selection and backfill bias, overfitting, data snooping and ignored costs are the default outcome, not rare cases. Any result that looks too good probably contains one of them.
3. **Simple, causal, explainable methods are the bar to clear.** Moving averages, linear or logistic regression, a static blend, and an equal-weight basket of the strategy's own universe are the benchmarks. Added complexity (Kalman filters, wavelets, random forests, gradient boosting, LLMs) must beat them out of sample, after costs, with statistical evidence. In the book's own tests it usually does not.
4. **Understand behaviour, and define success before you test.** Know how a strategy acts across regimes, focusing on drawdowns and the downside. Pre-register objectives and decision rules, use metrics that fit the objective, and accept "no" as a valid result. Most comparisons are statistically inconclusive, and the book gives a framework for acting anyway.
5. **Deploy as an unattended, fail-safe system.** Never rewrite the validated logic. Pin the environment, keep secrets out of Git, add run guards (trading-day and idempotency), log every decision, contain notification failures, write commands that fail loudly, and add redundancy before real capital depends on it.

---

## 2. Per-chapter digest

### Ch 1 – Introducing algorithmic trading
- **Definitions:**
  - *Systematic* means following pre-set rules.
  - *Quantitative* means the rules come from statistics or models.
  - *Algorithmic* means software runs the logic. Automated execution is secondary.
- **Treat each strategy as an asset class.** Know its risk/return behaviour, especially downside: VaR at 5%, max drawdown. Avoid "mental accounting": judge each strategy within the whole portfolio, including how several strategies interact.
- **Design questions to answer first:**
  - What to trade (data availability decides a lot).
  - Horizon (higher frequency is noisier and costs more).
  - Maintenance burden (start simple and build safeguards and notifications).
  - Leverage and shorting (a Sharpe above 2 usually means leverage).
- **Strategy output contract:** the strategy engine produces a **time series of target weights**. It is a DataFrame indexed by evaluation date with one column per asset, for example SPY/BIL at 1/0. That weights frame is what feeds the backtester.
- **Example objective style:** "7%/yr at 5% vol as a core holding." Objectives must be specific and measurable.

### Ch 2 – Python quant workflow
- **Four-step workflow:** data (pandas) → math (NumPy, vectorise) → logic (functions) → acceleration (GenAI, always verified).
- **pandas pitfalls:**
  - Use `join(how=...)`, not blind `concat`, so mismatched calendars are an explicit choice. `inner` is the safe default; `left` keeps a primary signal calendar.
  - `.shift()` is where lookahead creeps in.
  - Compound with `(1+r).cumprod()-1`, never `cumsum`.
  - Resample prices with `.last()` and volume with `.sum()`.
  - Watch the `(n,)` vs `(n,1)` shape mismatch when feeding sklearn.
- **"No loose code" rule:**
  - Small, single-purpose functions with verb names (`calculate_return`, `generate_signal`).
  - Type hints and docstrings; build small utilities upward.
  - Unit-test each level with known inputs.
  - **Never use globals for strategy parameters**; pass them as arguments so runs are reproducible.
- **GenAI rules:**
  - Detailed context up front, then constraints: no code without approval, one block at a time, no refactoring without asking, recommend git commits and a rollback plan.
  - Supply equations and sample input/output.
  - Never accept code you can't explain.
  - Verify all datetime, time-zone and market-calendar code by hand.
  - Don't use it for core strategy logic you don't understand.
- **Project conventions:** parquet in `/data`, results CSV in `/results`, dates as YYYY-MM-DD, lowercase snake_case columns, logging everywhere, a README.

### Ch 3 – Data retrieval
- **Five data-quality criteria:** accuracy, consistency (methodology never changes), completeness (including delisted names), timeliness, documentation.
- **Vendor checklist:**
  1. Read the docs.
  2. Pull a sample and compare it with a trusted source.
  3. Check a known split.
  4. Confirm the history goes back as far as advertised.
  5. Search for user complaints and trial the feed for a week.
  6. Understand what you're paying for.
- **Adjusted close:**
  - Adjustment factor = (Close − Dividend)/Close, compounded backwards through every dividend.
  - Providers differ, and history is recalculated over time, so **never mix providers' adjusted closes** and **cache downloads**.
  - Use adjusted prices for returns, performance comparison and most signals.
  - Use **raw close** for stop levels and for options/futures work.
  - VIX, rates and FX have no adjusted series.
  - yfinance: use `auto_adjust=False` to get both series; `end` is exclusive.
- **Point-in-time problem:** GDP and earnings are revised and index membership changes. Use ALFRED vintages (`fredapi.get_series_first_release`) for economic data. True point-in-time fundamentals are institutional-only (Compustat PIT, FactSet, LSEG, Bloomberg). Appendix C lists Sharadar and Norgate as the retail sources closest to point-in-time or survivorship-free.
- **Biases:**
  - *Survivorship:* testing on today's constituents only.
  - *Lookahead:* using data not yet available.
  - *Selection:* fix the universe rules (e.g., all sector ETFs with ≥10 years of history and ≥$500M AUM) before looking at performance. The start date is a selection choice too: starting in March 2009 flatters any long-only strategy.
  - *Backfill:* series added later, or reconstructed, such as VIX before 2003 or indicators discovered after the fact.
- **Minimum history by frequency:**

  | Frequency | Minimum | Acceptable | Gold standard |
  |---|---|---|---|
  | Daily | 2 yr (~500 obs) | 5 yr | 10+ yr |
  | Weekly | 3 yr | 5 yr | 10+ yr |
  | Monthly | 5 yr (60 obs) | 10 yr | 20+ yr |

  Cover at least one full cycle (7–10 years). Check coverage of named stress periods: 2000–02, 2008–09, 2015–16, 2017 low vol, 2020, 2022.
- **Regime vs structural change:** regimes are cyclical and recur; structural changes are permanent, so very old data can hurt.
- **Validation step:** find each ticker's first valid date (the latest one is the binding constraint; VIXY starts in 2011), then count NaN, zero and negative values.
- **Storage and caching:**
  - Parquet is the default format.
  - Check the cache before downloading; date-stamp filenames; add a refresh flag.
  - Refresh monthly for research, daily for live.
  - SQLite or Postgres later.
- **When to pay for data:** you need uptime, intraday data, fundamentals, or you trade real money.
- **Economic data** only suits slow macro regime models (monthly or quarterly).

### Ch 4 – EDA
- **"Doctor's exam" before treatment:**
  - `.info()`: DatetimeIndex, frequency, non-null counts, dtypes.
  - `.describe()`: sanity ranges (monthly mean roughly ±2%; extremes should line up with known crises).
- **Plots:**
  - Single series to judge trend vs stationarity.
  - Multi-panel for each asset's own behaviour; rebased-to-100 overlays to compare performance.
  - **Log scale** for wide ranges.
  - Rolling 3-year returns to check consistency and return clustering.
  - Histograms with a normal overlay, plus skew and kurtosis (fat left tails).
  - Scatter plots, correlation heatmaps, and **rolling correlation**. Example: SPY/TLT correlation flipped positive in 2022.
- **Case study findings:**
  - VIXY loses about 44%/yr, has kurtosis around 9.6 and positive skew (contango bleed plus crisis spikes).
  - The SPY–VIXY 63-day rolling correlation is stably negative.
  - VIX regimes: roughly <15 low, 15–20 normal, 20–30 elevated, >30 high, >40 crisis.
  - Box plots of returns by VIX regime show VIXY's median return turning non-negative only in the elevated and high regimes.
- **Short-vol warning:** XIV lost 96% in one day in February 2018.
- **EDA's output is a falsifiable hypothesis.** Here: hold VIXY only when VIX is elevated, otherwise hold BIL.

### Ch 5 – Data preparation
- **"Every transformation is a decision."**
- **Missing data — diagnose the cause, then pick the remedy:**

  | Cause | Remedy |
  |---|---|
  | Outage | Re-download |
  | Partial data | Verify row counts, re-download |
  | Rate limit | Add delays, re-download |
  | Placeholder values | Convert to NaN, then choose a remedy |
  | Ticker not yet listed / different inception dates | Align with `dropna` |
  | Delisting | Truncate or exclude |
  | Halt of 1–2 days | Forward fill |
  | Long halt | Exclude the period |
  | Thin trading | Forward fill occasional gaps; exclude if frequent |
  | Different calendars | Choose a reference calendar |
  | Low-frequency merge | Forward fill the slower series |

  - **Never backward fill; never interpolate prices.**
  - Forward-filled values understate volatility. Add a flag column when the gap itself carries information.
- **Resampling:**
  - `last` for prices; `sum` for volume, dividends and flows; `mean` only for things like average spread; `ohlc` for bars.
  - Use the newer aliases `ME`/`QE`/`YE`.
  - Upsampling is only for alignment, with forward fill.
- **Outliers:**
  - Detect on returns, not prices: |z| > 3–4 or 1.5×IQR (3× for stricter).
  - Use detection as a screen, not an automatic deletion rule.
  - Keep real extremes in time-series strategies.
  - **Winsorise only cross-sectionally:** 1% default, 2.5% for covariance or optimisation, 5% rarely.
  - Keep tails for VaR.
  - Verify against a second source before removing anything.
- **Returns:** simple returns for aggregating across assets and for reporting; log returns for aggregating across time and for statistical modelling. Never mix them.
- **Rolling features:**
  - Moving average: start with a long window.
  - Rolling volatility: annualise ×√252, and use it for vol-targeted sizing.
  - Donchian highs/lows.
  - Rolling correlation over 30–90 days.
  - Rolling z-score.
  - Leave warm-up rows as NaN.
- **Lookahead audit:**
  - Ask of every `.mean/.std/.quantile/.rank` call: "Would I have known this value at the time?" Full-sample z-scores and `qcut` leak; use expanding or rolling versions.
  - **Mechanical test:** compute the transformation on the first N rows and compare it with the full-sample run for those same rows. Any mismatch means leakage.
- **VIXY features:**
  - SPY 10-day rolling std of returns, annualised.
  - VIX 90-day SMA.
  - Drop the 89 warm-up rows.

### Ch 6 – Removing noise (signal processing)
- **Diagnostics before any filter:**
  1. Four moments plus Jarque–Bera.
  2. ADF stationarity test (p < 0.05 means stationary).
  3. ACF/PACF.
  - If autocorrelation is near zero (SPY daily returns), no filter will help.
  - VIX levels have lag-1 autocorrelation above 0.8 that persists for months, so they are filterable.
- **Fixing non-stationarity:**
  - First difference (returns) or detrending.
  - **Fractional differencing:** step d from 0.1 upward in increments of 0.1, take the first d that passes ADF, and stop there. For SPY d = 0.5, which keeps lag-1 autocorrelation of 0.82 versus about 0 for returns. Use it mainly for ML features.
- **Moving averages are low-pass filters:**
  - SMA lag is about (N−1)/2: the 90-day SMA lags about 44 days, the 90-day EMA about 20.
  - They are transparent, one-parameter, causal and stable. **Start here.**
  - In the strategy, SMA and EMA were indistinguishable (p = 0.95).
- **ARIMA (Box–Jenkins):** identify from ACF/PACF, estimate, then check that residual ACF is clean.
  - Good level forecasts, no directional skill.
  - Keep it to AR(1)/AR(2) on volatility, or ARIMA(1,1,0)/(0,1,1) on rates.
  - Use it as a baseline an ML model must beat.
- **Boundary/edge effects (key deployment insight):**
  - *Batch filters* (Fourier, wavelets) rewrite past values when new data arrives, a hidden lookahead.
  - **Test:** filter the series, record the last 30 values, add 5 new days, recompute.
  - Results: Kalman changed 0; Fourier averaged 0.14 VIX points (max 0.37); wavelets averaged 0.23 (max 0.93).
  - Right-edge reliability ranking: Kalman ≈ fractional differencing (safe) > wavelets (use with caution) > Fourier (offline only).
- **Five questions for choosing a technique:**
  1. What question am I answering?
  2. Does the data have the structure the technique assumes?
  3. Can it run reliably live (edge effects)?
  4. Does it survive out-of-sample testing?
  5. Is the improvement statistically significant?
- **Decision matrix:**
  - Trend smoothing → moving average.
  - Short-horizon level forecast → ARIMA.
  - Adaptive smoothing or state estimation (hedge ratio, beta, fair value, adaptive vol) → Kalman. Q is process noise and R is measurement noise; the Q/R ratio sets responsiveness. Sensitivity is high, so sweep it.
  - Cycles → Fourier. Daily equity data has none; intraday or seasonal data may.
  - Multi-scale research or regime detection → wavelets. Detail-coefficient energy spiking across all scales signals a regime break.
  - ML features → fractional differencing.
- **"Complexity must earn its place."**

### Ch 7 – Evaluating performance
- **Define the objective and the significance test before building.**
- **Evaluation flow:** standalone → benchmark → peer group.
- **Returns:**
  - Trailing returns over 1/3/5/10 years together, watching for base effects. Quit early if every window is poor.
  - Calendar-year returns: is performance clustered? Do the worst years fit the design? In how many years did it beat the benchmark?
- **Risk:**
  - Standard deviation, downside deviation (target 0).
  - Max drawdown plus **all drawdowns above a threshold** (e.g., >10%) and a top-5 drawdown table compared against the benchmark's stress episodes. Example: the 50/200 crossover protected in slow declines and failed in fast crashes.
  - VaR95 and CVaR (mean loss beyond VaR).
- **Risk-adjusted ratios:**

  | Ratio | Formula / guidance |
  |---|---|
  | Sharpe | (mean − rf)/σ. Always ask: arithmetic (mean×252) or geometric (CAGR) annualisation, and which rf? (0.752 vs 0.715 on the same series.) Treat >1 long-only as suspicious and >2 as a red flag (leverage, illiquidity or lookahead). |
  | Sortino | Downside deviation only, target 0. Compare only with other Sortinos. |
  | Calmar | CAGR/\|MDD\|. >1 excellent, 0.5–1 good, <0.3 concerning. |
  | Ulcer Index | RMS of the drawdown series (depth and duration). |
  | Ulcer Performance Index (Martin) | Excess return / Ulcer Index. The author prefers it to Calmar. |
  | Information Ratio | Active return / tracking error. 0.5 ≈ top quartile, 1.0 ≈ top decile (Grinold–Kahn). Gameable through benchmark choice and closet indexing. |

  Treynor, Omega, Sterling and Burke are also mentioned. **Use a focused set of about five metrics.**
- **Trading metrics:**
  - Win rate.
  - Profit factor = gross profit / |gross loss|: >1.5 solid, >2 excellent, <1.2 too thin after costs.
  - Payoff ratio (average win / average loss).
  - **Red flag:** win rate >75% with payoff <0.5, the profile of a short-option or picking-up-pennies strategy.
  - Expectancy = WR·avgW − (1−WR)·avgL.
  - Kelly fraction: use half or a quarter.
  - Risk of ruin.
  - Tail ratio = |p95|/|p5|.
- **Rolling 3-year analysis (author's favourite):**
  - % of windows beating the benchmark: >60% required, >70% excellent, >80% suspicious.
  - Compare the worst window with the benchmark's worst.
- **Tools:**
  - QuantStats (pin 0.0.81; 0.0.64 had a CAGR bug that divided calendar days by 252) for the quick HTML pass.
  - PyFolio (unmaintained) for presentation only.
  - **Your own `calculate_performance_metrics()` is authoritative.**
  - The author prefers monthly returns (`periods=12`).
- **False discovery:**
  - 100 coin-flip strategies produced 4 with Sharpe >1, and the best (1.12) beat the real VIXY hedge (0.92).
  - Family-wise error rate = 1 − 0.95^k (5 tests → 22.6%, 20 → 64%). Apply **Bonferroni α/k**.
- **Two tests:**
  - Paired t-test on daily return differences.
  - **Bootstrap CI** on the Sharpe difference: resample days with replacement thousands of times.
- **Data needed to detect a Sharpe difference ΔS (5% significance, 80% power):** ≈ **(2.8/ΔS)² years**. ΔS 0.2 → 196 years; 0.5 → 31 years; 0.04 → about 4,000 years.
- **Three-bucket decision framework:**
  - **A – significantly worse:** reject; don't optimise it.
  - **B – significantly better:** proceed to OOS/WFA, but don't deploy on that alone.
  - **C – not significant** (the usual case): continue only if (1) there is an economic rationale, (2) the point estimate is favourable, and (3) there are structural advantages. Otherwise drop it.
  - **Document every decision.**
- **Filter verdicts (Sharpe / MDD / p):**

  | Filter | Sharpe | MDD | p | Bucket |
  |---|---|---|---|---|
  | SMA | 0.923 | −20.6% | — | baseline |
  | EMA | 0.925 | — | 0.95 | C, drop |
  | Kalman | 0.967 | −18.5% | 0.44 | C, promising (bootstrap CI −0.152…+0.211) |
  | Fourier | 0.572 | −25.0% | 0.007 | A, reject |
  | Wavelet denoise | 0.697 | — | 0.24 | C, drop |
  | Wavelet trend | 0.586 | — | 0.03, fails Bonferroni | C, drop |

### Ch 8 – Backtesting
- **A backtest measures one historical price path.**
- **Failure modes and defences:**

  | Failure mode | How it enters | Defence |
  |---|---|---|
  | Overfitting | Parameter tuning on the full sample | Limit parameters, require a prior rationale, OOS testing |
  | Survivorship | Current universe only | Point-in-time data, or prefer ETFs |
  | Data snooping | Iterating on the same data | Hold-out sample touched once; WFA |
  | Lookahead | Future data in past signals | Shift weights 1 day; expanding normalisation; no batch filters; don't select strategies on full-sample stats |
  | Ignored costs | Frictionless assumption | Realistic costs (below) |

  **Lookahead test:** was every input for date T knowable before the open on T?
- **Costs:**
  - Commission is fixed.
  - Slippage and spread vary and widen in stress (SPY spread is 1–2 bp).
  - Market impact scales with size. Test at both small and large capital.
  - **Rule:** if the edge disappears at **5 bp one-way**, there is no edge. 5 bp/day of daily rebalancing costs about 12%/yr.
  - The author's Bitcoin strategy died at 1.5% per trade × 50 trades a year.
- **Eight criteria for a backtesting library:**
  1. Correct metric methodology (CAGR with the right day count; read the source).
  2. Separate commission and slippage parameters.
  3. Execution timing (signal at the close, trade at the next open; bt and VectorBT are close-price approximations).
  4. Cash accounting (idle cash in BIL earns the T-bill rate; whole vs fractional shares).
  5. Multi-asset support with shared cash and sells before buys (`cash_sharing=True`, `call_seq='auto'`).
  6. Extractable return series (`portfolio.returns()`, or `res.prices.pct_change()` in bt). Run it through your own toolkit, which stays independent of the library.
  7. Active maintenance (Zipline, Backtrader and PyFolio are effectively dead).
  8. Transparent mechanics.
  - Rejected: Backtrader (unmaintained), Backtesting.py (CAGR bug in 0.6.5), qf-lib (too heavy).
  - Chosen: bt 1.1.5 and VectorBT 0.28.5.
- **Adjusted prices are mandatory for vectorised engines:**
  - Missing dividends cost SPY about 1.5–2%/yr, roughly 23–32% cumulative over 14 years.
  - Build synthetic price series as cumprod(1 + adjusted returns).
  - Adjusted prices assume instant reinvestment, which slightly overstates returns. The benchmark must use the same convention.
  - VectorBT `size_granularity=1` forces whole shares.
  - Weights can be daily or set only on rebalance dates (watch for sparse-weight drift).
- **Workflows:**
  - bt, 8 steps: trimmed adjusted prices → weights DataFrame → commission function → algo stack → run → extract daily returns → resample monthly → own metrics.
  - VectorBT, 7 steps: the same, with fees and slippage passed as separate parameters.
- **Slippage estimates are a floor.** Order-book depth is unmodelled.

### Ch 9 – Out-of-sample testing (fixed-parameter strategies)
- **Pre-validation gate:**
  - Fixed parameters (e.g., VIXY's 90-day MA, 10-day RV window, 20% cap) → OOS holdout, ideally followed by **WFA without refitting**.
  - Parameters that refit → skip straight to WFA with refitting.
  - Statistical strategies still need periodic **health tests**, at least at year-end. ML models retrain on a schedule or when a health test fails.
- **Eight-step OOS process:**
  1. **Gate.**
  2. **Preregistration.** Write down the objective and binary decision rules before testing. Examples: "CAGR > 15% and MDD not worse than −10%"; "Sharpe/Sortino difference significant"; "beats benchmark in >60% of rolling 3-year windows".
  3. **Chronological split, never random.**
     - 70/30 is the default (60/40 or 50/50 also used).
     - Ideally three-way: train (explore freely), validation (iterate with discipline, log every variant), holdout (touched once).
     - Use two-way only when there are too few regimes.
     - Document exact dates, percentages, rationale, data source, cleaning steps and access order. Use numbers, not vague words.
     - The VIXY split trains on 2011–2021 (keeping COVID in training on purpose) and tests on 2022 onward.
  4. **Run the holdout** with the frozen parameters.
  5. **Read the result only against the preregistered rules.** Ask: "Would I have made this decision before seeing the result?"
     - Pass → no tinkering; improvements become a new project.
     - Fail → iterate only on validation data and wait for **fresh** holdout data.
     - Ambiguous → go to step 6.
  6. **Four diagnostics:**
     - Regime breakdown (bull, bear, high-vol).
     - Signal frequency, training vs holdout (VIXY's hedge was on 20.1% of training days and 21.4% of holdout days).
     - Rolling beat-rate (12-month windows for a short holdout; 65% is credible, 35% means the result was rescued by a few periods).
     - Parameter sensitivity (80 vs 90-day MA, 12 vs 10-day RV, 18% vs 20% cap).
  7. **Resolve:**
     - 7a – diagnostics clean: "passes with regime caveats". Don't "fix" it.
     - 7b – diagnostics fail: a **bug** may be fixed and rerun; a **specification gap** may be clarified; a **non-generalising parameter** means formal iteration.
  8. **Final holdout, run once.** No new metrics, no cherry-picked sub-periods, no benchmark swaps.
- **Iteration protocol:**
  1. Write down the lesson and a hypothesis.
  2. Commit to the specific change in writing.
  3. Run on validation only, **one change at a time**.
  4. Log it in the **strategy graveyard**.
  5. Stop after **3–5 iterations**.
- **Reality note:** most practitioners iterate freely. It sometimes works thanks to a real economic mechanism, conservative sizing, short deployments, or the benign 2010–20 market. **Size positions in proportion to the validation gap you accepted.** Reference: Bailey, Borwein, López de Prado and Zhu (2014) on backtest overfitting.

### Ch 10 – Walk-forward analysis (refitting strategies)
- **What WFA tests:** the *process* of estimating parameters. Case study: Seggebruch's (2016) sector rotation, which fits an OLS regression per sector to predict the 12-month forward return, then applies a 1/N equal weight across sectors with a positive prediction and puts the rest in cash. There are 9 sectors × 6 coefficients × 17 annual folds.
- **Nine steps:**
  1. **Lookahead trap.**
     - Training cutoff = test start minus one full target horizon. For a 12-month target and test year T, train through Dec 31 of T−2.
     - Assert that no training label overlaps the test fold.
     - Generalise: back off by the longest forward-looking window anywhere in the features or target.
  2. **Expanding vs rolling window:**
     - Ch 10 says rolling is impractical with <4 years per fold; Appendix B says <5 years. Either way, default to expanding when data is short.
     - Theory-based relationships favour expanding; empirical ones favour rolling.
     - Regimes must last longer than the rolling window for rolling to help.
     - Stable asset classes favour expanding; evolving ones (crypto, EM) favour rolling.
     - Otherwise run both. The case study: expanding 7.89% CAGR, rolling 8.25%, with drawdown about half of SPY's in both.
  3. **Loop:** subset with the corrected cutoff → fit → store coefficients (fold × asset) → predict (long format) → apply the trading rule → wide weight matrix.
  4. **Backtest** with the correct `periods_per_year` (252/52/12). Passing 252 for monthly data misstates volatility by about 4.5×.
  5. **Diagnostics:**
     - Stacked-area weight chart.
     - Per-asset prediction chart with buy/no-buy zones.
     - **Coefficient stability.** The real question is whether the configurations agree. Expanding-window convergence can be a stale artefact.
     - Model quality: sign agreement, hit rate within the buy set, **return-when-buy vs unconditional return** (the most important), OOS R² (often low or negative), MAE.
     - Value often comes from the trading rule and the cash sleeve, not per-asset forecast skill.
  6. **Multiple comparisons:** 918 coefficients will give about 46 "significant" t-stats by chance. Read patterns across folds, not individual t-stats.
  7. **Verdict:** stable → validated; unstable → reject, don't patch; mixed → "validated with character documented".
  8. **Documentation:** headline results per configuration, diagnostics and disagreements, regime character, open questions.
  9. **Iteration:** the same discipline as Ch 9. A meaningful specification change requires a fresh WFA (17 folds give 17 chances to look good by accident).
- **When WFA is overkill:**
  - Structural, economically chosen parameters (VIXY).
  - Conventional parameters (50/200). "Optimised" 47/213 windows are slow-motion overfitting.
  - Rare-event strategies, where regime-conditioned analysis is better.
- **Tools:** `vbt.Splitter` for production, but only after doing it manually once.
- **Limits:** paper trading checks mechanics only. Live trading at small size is the real test.

### Ch 11 – Spotting a bad backtest (forensics)
- **Mindset:** every backtest you see was selected; there is a graveyard of strategies that failed. Three root causes: bad data (survivorship), bad code (lookahead), bad modelling (overfitting).
- **How big survivorship bias is:**
  - Deep-value returns 30.1% → 24.6% once delisting returns are included (Beaver et al. 2007).
  - Mutual funds 0.4–1.2%/yr; hedge funds 4.4%/yr (Malkiel–Saha).
  - Still 0.6% of alpha in 1991–2020 (Dimensional).
  - **Hidden sources:** fund databases that drop dead funds, ETF current holdings projected backwards (e.g., VIG), crypto.
  - Two questions to ask: does the data include inactive securities, and is membership point-in-time?
- **Where to look for lookahead in code (most common first):**
  1. **Shift errors:** the signal must be `signal.shift(1) * returns`. A signal can never earn the return of the bar that produced it.
  2. **Full-sample normalisation:** use expanding mean/std and expanding rank.
  3. **Resampling leaks:** a month-end signal must be applied to the *next* month.
  4. **ML preprocessing:** fit scalers, PCA, encoders and imputers on training data only, save the pipeline, and apply `.transform` to test data.
- **Quantify bias by running the flawed and correct versions side by side.**
  - SPY z-score mean reversion: 44 bp CAGR gap; signals differed on 10.1% of days.
  - SPY/RSP spread: signals differed on 17.3% of days.
  - **Audit heuristic:** any signal column with mean ≈ 0 and std ≈ 1 over the full sample is suspect for full-sample standardisation.
- **Signs of overfitting:**
  - Equity curve too smooth.
  - Drawdown implausibly small for the return.
  - Oddly precise optimum.
- **Parameter-sensitivity heatmap (in-sample vs OOS) and per-parameter neighbour test:**
  - Robust results show a plateau, and the in-sample and OOS lines degrade together.
  - Overfit results show a spike, and the OOS surface inverts. In the SMA grid, the in-sample optimum 10/75 had Sharpe 0.79; moving to 10/50 gave 0.36, and the OOS ranking inverted.
  - **Deploy the plateau centre, not the peak:** take the median parameters among combinations within 10% of the peak in-sample Sharpe.
  - For large grids, search coarse then fine, or use random or Latin-hypercube sampling.
- **Degrees of freedom:** aim for several hundred *independent* observations per free parameter. The effective sample is counted in holding periods.
- **Forensic red-flag checklist (thresholds):**
  - Sharpe >2 for daily or monthly strategies.
  - Win rate >65% (normal is 50–60%), unless the strategy sells options; always check profit factor.
  - |MDD| < 0.5 × CAGR.
  - Top 10% of winning periods >50% of total profit (unicorn concentration).
  - Rolling consistency: Ch 11 uses <60% of rolling 3-year windows beating the benchmark; Appendix B uses <60% positive rolling 12-month periods.
  - Also: drawdowns that recover too neatly, and samples under 3 years.
  - Look at both daily and monthly drawdowns.
- **Case study:** Maewal–Bock paired switching (SPY/AGG, z-score of the 60-day return spread).
  - The flawed full-sample z-score gave 8.84% CAGR and Sharpe 0.70; the correct expanding version gave 6.40% and 0.50.
  - **Both versions get identical verdicts on all five results-based checks.** A results audit is necessary but not sufficient; code audits are mandatory.

### Ch 12 – Time-series models
- **Price-only forecasting of equity returns fails** (Welch–Goyal 2008; Goyal–Welch–Zafirov 2024, 29 predictors that fail OOS).
- **Five tutorial errors:**
  1. Random train/test splits.
  2. Fitting on everything and predicting in-sample.
  3. Same-day information in features.
  4. Multi-step batch forecasts presented as daily signals.
  5. RMSE on price levels.
- **Four-step evaluation for any forecaster:**
  1. ADF stationarity check.
  2. Model order (auto_arima by AIC, stepwise; cross-check against ACF/PACF; d must be an integer).
  3. **Walk-forward one-step-ahead:** refit on a rolling window (504 days) every step; thousands of refits.
  4. Convert to a long/cash signal and benchmark against buy-and-hold, **before costs first**.
- **Hit-rate significance:** SE = √(0.25/N), 95% band ≈ 50% ± 2·SE. With N = 4,172 the band is 48.5–51.5%; with N = 500 you need more than 54.4%.
- **Results:**
  - ARIMA(0,0,1) on SPY: hit rate 48.3%, CAGR 4.5% vs 14.8%.
  - ARIMA(1,0,4) on VIX: forecast/actual correlation 0.96 but directional accuracy only 51.5%. Useful for **regime/level identification, not direction**.
  - Logistic regression (monthly, 7 features: 1/3/12-month momentum, VIX, VIX vs its 90-day MA, 21-day RV, 10y−2y spread): accuracy 67.1% = the naive base rate; recall on down months 12.7%. Its lower drawdown was luck from unstable coefficients, so it is not deployable.
  - Prophet on SPY: 50.1%. Prophet on PPI corrugated boxes: MAPE 4.69%, correlation 0.98 over 30 years.
- **Lessons:**
  - The data's properties decide whether any model can work.
  - **Level correlation ≠ directional skill.**
  - Always compare against the majority-class base rate under class imbalance.
  - Standardise using training-window statistics only.
  - Combination forecasts (Rapach–Strauss–Zhou) motivate ensembles.

### Ch 13 – Strategies (signal → weights → harness)
- **Pipeline contract:**
  - The signal produces a **sparse weights CSV**: rows only on trade dates, each row summing to 1, no NaNs, no negatives.
  - `vectorbt_harness.py` uses adjusted prices and whole shares, applies **10 bp commission + 5 bp slippage**, runs with and without costs, scores monthly returns against a benchmark with the Ch 7 toolkit.
  - Each strategy gets: an objective (absolute vs risk-adjusted), a pipeline, results, and lessons.
  - All strategies trade liquid ETFs (no capacity issues) with fixed rules.
- **Strategy 1 – Bollinger mean reversion (built to fail):**
  - Universe of 50 ETFs. 20-day MA and SD of price using data up to the prior close. Enter when price < MA − 3σ, rank by depth of breach, hold at most 5 at 20% each, exit at the middle band.
  - Iteration 1: 115% total return gross, **38%** after costs vs SPY 676%. MDD −35.6% vs −50.8%. Average 2.05 of 5 slots used.
  - Iteration 2 added an 8% stop and a 20-day time stop: 34.6% after costs, more trades. Band exits averaged +3.16% while stop exits averaged −9.97% and time exits −3.26%. In a 3×3 sweep, all 9 cells lost return.
  - **Lessons:**
    - Single-indicator systems (RSI, MACD too) don't survive costs.
    - Stops conflict structurally with mean reversion.
    - Cost drag is spread across many trades.
    - Change one switch at a time; the switchable position loop reproduces the baseline exactly.
- **Strategy 2 – Antifragile Asset Allocation (Giordano 2019):**
  - 11 sector ETFs plus a hedge sleeve, with SHY as cash.
  - TRank = 0.25·Rank(M) + 0.25·Rank(V) + 0.25·Rank(C) − 0.25·T + M/n.
    - M = 12-month rate of change (the paper uses 4 months).
    - V = std of the last 36 monthly returns (the paper uses GARCH).
    - C = average 4-month correlation with the group.
    - T = trend flag from a 42-day ATR band.
  - Pick the top 5 sectors and top 3 hedges, positive momentum only, 20% each, rebalanced monthly.
  - Result: 10.26% vs SPY 14.64%, Sharpe 0.888 vs 1.015, MDD −19.4% vs −23.9%.
  - **Knockout test:**
    - Dropping correlation *improved* it (11.62%, Sharpe 0.957).
    - Momentum alone gave 11.58%.
    - Dropping volatility hurt (8.96%); dropping momentum hurt (9.33%).
    - Trend had little effect.
    - So the score is overbuilt: simplify, but don't crown the single best cell.
  - **Fair benchmark:** an equal-weight basket of the same 11 sectors, rebalanced annually, *beat* it (12.77%, Sharpe 0.93).
  - **Sweep shape:** a plateau is OK. If performance keeps rising toward the edge of the range, don't tune that parameter.
- **Strategy 3 – Canary market-cap rotation (Richman 2026 / Keller–Keuning HAA):**
  - 13612 momentum = mean of the 1/3/6/12-month returns.
  - If TIP's 13612 momentum is >0, hold 100% of the best of SPY/MDY/IJR; otherwise hold 100% SHY. Rebalanced monthly. Benchmark is VTI.
  - **Evaluate the gate as a classifier first:**
    - Accuracy 0.642 vs 0.665 for always-invested (class-imbalance trap).
    - Precision 0.45, recall 0.33.
    - **Payoff-weighted confusion matrix:** saves averaged −4.81%, misses −3.36%, false alarms +3.83%.
    - Event study over 6 crises: it wins in slow bears (2008, 2022) and structurally fails in V-shapes (2020).
    - Persistence: 34 switches in 258 months; 8 of 17 defensive spells lasted only one month.
  - After costs: 10.08% vs VTI 10.92%; **MDD −27.9% vs −50.8%**; Ulcer 6.37 vs 11.64; Sharpe 0.76 vs 0.71; IR −0.105.
  - **Knockout:** without the canary, CAGR 8.22% and MDD −54.6%. The canary *is* the strategy.
- **Strategy 4 – Box PPI rotation (Belobrad–Vojtko 2025):**
  - Uses **first-release** PPI from ALFRED, shifted 1 month for the publication lag.
  - Compare PPI against its 3/6/9/12/24/36-month SMAs; each SMA the PPI sits below casts an offensive vote.
  - XLY weight = votes/6; the remainder is split equally across XLU/XLV/XLP. Monthly.
  - **Revision-gap check:** 131 of 330 months were revised, but the largest revision was ~1%, so revisions were immaterial for this series.
  - After costs: 10.54% vs SPY 9.89% vs a static equal-weight blend of the four sectors at 9.35%. MDD −38% vs −51%. Sharpe 0.772 vs 0.783 for the equal-weight blend.
  - The signal adds about 1.2%/yr over the static basket.
- **Strategy 5 – Cross-sectional momentum (Jegadeesh–Titman):**
  - 58 ETFs chosen on structural grounds (40 equity, 9 fixed income, 9 alternatives).
  - Rank by trailing 12-month return (12-0), hold the top 5 at 20%, monthly. Funds join the universe once they have 12 months of history.
  - 13.19% vs 10.69% CAGR, vol 18.8% vs 14.7%, **MDD −51.4%**, Sharpe 0.70 vs 0.73.
  - Beat SPY in 79.1% of rolling 3-year windows. Five drawdowns of 15% or more vs three for SPY.
  - It rotates into bonds and commodities on its own (emergent allocation).
  - It is a return engine, not a risk reducer; size it for crashes.
- **Strategy 6 – Bitcoin multi-window MA vote (Detzel et al. 2021):**
  - Price vs lagged 1/2/4/10/20-day MAs; weight = votes/5; cash earns 0%. The weight changes on about 70% of days.
  - Before costs: Sharpe 1.15 vs 0.78 for buy-and-hold, MDD −53% vs −76%.
  - After 15 bp costs: CAGR 39%, Sharpe 0.77. **Turnover erases the edge.** Exchange fees matter (up to 1.5% per trade at some venues).
- **Committing capital:** average in over 3–4 months on a pre-set schedule, because start-date risk is large.

### Ch 14 – The machine-learning ladder
- **The ladder:** linear/logistic → GAM → tree → random forest → gradient boosting → deep learning. Flexibility rises, so variance and loss of interpretability rise too.
- **Four gates before using ML** (the default is the simpler method):
  1. **Interactions:** do you have a *theory* of conditional effects?
  2. **Non-linearity:** fit the linear model and plot residuals against each feature and against predictions. Structure justifies climbing; random scatter means stop.
  3. **Data:** count rows, not years, and count after splitting. Linear models need tens of observations per feature; trees need several hundred rows. Forty years of monthly data is only 480 rows, and ML *will* overfit.
  4. **Interpretability:** SHAP and LIME explain individual predictions, not the mechanism.
- **Rung notes:**
  - **Linear:**
    - Regularise: ridge for correlated features; lasso for feature selection; elastic net rarely beats lasso, and its extra parameter invites overfitting the tuning.
    - Sweep the penalty; only a narrow band is useful.
    - Standardise before regularising. Watch for multicollinearity, stationarity, outliers.
    - The logistic threshold needn't be 0.5.
    - Fast refits suit WFA.
    - Wins with small samples, few features, additive effects, weak signals, or when you must defend the model. It is always the baseline.
  - **GAM:** splines, knots (place at quantiles), smoothing penalty. Edges are unreliable. PyGAM.
  - **Tree:** depth ≤4–5 for a few hundred rows; min-samples-per-leaf is the better control. Greedy and unstable, cannot extrapolate. Use it for understanding and communication, not trading.
  - **Random forest:**
    - Bootstrap rows plus a random feature subset per split; several hundred trees.
    - `max_features` = √p (classification) or p/3 (regression). Constrain leaf size.
    - OOB error does not replace OOS testing.
    - Use **permutation importance on test data** and permute correlated groups together; impurity importance is biased.
  - **Gradient boosting:**
    - Learning rate 0.01–0.05 with **mandatory early stopping**.
    - Depth 3–6, starting low; row and column subsampling 0.7–0.8; L1/L2 leaf penalties.
    - Needs thousands of rows. LightGBM preferred.
    - The hyperparameter search is where you overfit.
  - **Deep learning:** avoid unless you have hundreds of thousands of observations or more (HFT, order books, alt data, NLP).
- **AutoML (FLAML):** use it to *locate* the rung, restrict the model list, and still beat the linear baseline out of sample.
- **Challenges:**
  - **Leakage:** split first; fit every transformation, feature selector and imputer inside the training window.
  - **Non-stationarity:** relative or rolling-normalised features, a regime feature, rolling retraining, cross-regime validation.
  - **Targets:** aggregate over time, use classification if direction is enough, match the rebalance horizon, set thresholds above costs.
  - **Features:** relative measures (ranks, percentiles of own history, vol-normalised returns); remove redundant features.
  - **Class imbalance:** use precision, recall and confusion matrices; class weights; a lower threshold; or the **probability as a continuous sizing signal**.
  - **Maintenance:**
    - Monitor feature drift against the training distribution.
    - Monitor the distribution of predictions.
    - Write the retraining policy in advance, on a fixed schedule, not "when it degrades".
    - **Run a baseline in parallel.**

### Ch 15 – ML in practice (all four gates say "no")
- **Target:** will SPY fall ≥2% next day (classification). The base rate is 3.88% (211 of 5,436 days), so the naive accuracy is 96%.
- **Good-target criteria:** actionable, economically meaningful (beats costs), rare but learnable, horizon matches the decision, unambiguous.
- **Assets:** SPY and IEF are traded; GLD, XLF and ^VIX are feature-only. Keep **separate price tables**, `feat_px` and `bt_prices`, so a late-inception feature asset doesn't truncate backtest history. Alternatives: use index data or splice a longer fund (IEF + VFITX).
- **23 features in 7 groups:**
  - 1-day returns.
  - Deviation of each return from its own 25-day average.
  - SPY 5-day and 25-day RV and their ratio.
  - VIX block: level, change, 60-day z-score, variance risk premium.
  - XLF, IEF and GLD returns relative to SPY.
  - 20-day and 60-day momentum plus drawdown.
  - Log-volume **60-day rolling** z-score (rolling rather than expanding, because volume shifts regime).
- **Construction checks:**
  - Build the target with `shift(-1)` and verify it by hand on known dates (e.g., Feb 26–27, 2007).
  - Daily rather than weekly, because weekly gives 5× fewer rows (Gate 3). A daily target can still be refit weekly.
- **Six-step leak-free recipe:**
  1. Split chronologically.
  2. Fit the scaler on train.
  3. Train.
  4. Transform test with the training scaler.
  5. Predict.
  6. Evaluate.
  - Train ≤2018 (3,492 rows, 138 events); test 2019+ (1,883 rows, 73 events). Check that event rates are similar.
  - **Purge** the last training row, whose forward label straddles the split.
  - Use `TimeSeriesSplit`, never KFold.
  - Scale for every model, even RF, so the comparison is fair.
  - Use `class_weight='balanced'` (about 24×) before trying resampling.
  - With only 73 test events, AUC is precise only to about ±0.01.
- **Evidence:**
  - AUC: logistic 0.781 vs RF 0.784. FLAML picked a linear SGD model (0.777).
  - At **matched flag rates** (the riskiest 10% of days), **lift** = hit rate / base rate: logistic 4.12, RF 3.57 → Gate 2 fails.
  - RF importance: VIX, drawdown, RV, momentum — economically sensible, so Gate 1 passes.
  - RF at 0.5: precision 19%, recall 33%. **High VIX predicts the size of the move, not its sign.**
- **Pricing the signal:**
  - The naive full IEF switch, swept across thresholds 0.30–0.60, lost to SPY every time and had deeper drawdowns.
  - The fix: cut SPY to 60% for a 5-day hold, extended on repeat signals (31 rows of weights).
  - Even the fix lost to a **static 85/15** blend at the same average exposure: 15.51% / −22.9% / 1.053 vs 15.18% / −25.8% / 1.040. So Gate 4 fails.
- **Rejected alternatives:** weekly horizon, WFA (doesn't create data), deep learning (predicted "no drop" 90% of the time), a rarer 5-day −5% target (CV folds ended up single-class), 3-month cross-sectional sector prediction (AUC < 0.5).
- **"A correct no is the process working."**

### Ch 16 – LLMs as alpha generators (FOMC statements)
- **Where LLMs help:** on unstructured text no one has turned into numbers yet (statements, transcripts, filings, footnotes, credit agreements), **never on price series**.
- **Specify five decisions before scoring:** document type, release time, holding horizon, asset, action. The action is set by economic reasoning: hawkish → tilt to IEF over SPY, a relative trade.
- **Scorer design:**
  - Treat the prompt as a parameter: role, context, constrained JSON output (integer −5…+5), defined anchors for the scale ends and middle.
  - Instruct "judge only this text" (otherwise the model's historical knowledge is lookahead in prose).
  - Ask for a short reason for auditing, and record a version string.
  - **Don't tune the prompt on returns** (p-hacking in English). Improve it by the quality of its reasons, freeze it, then test.
- **Non-determinism:**
  - Temperature 0 is not deterministic: in 30 documents × 10 runs, one document wavered.
  - Across providers, one document differed by 4 points.
  - **Version (provider, model, prompt, temperature) as one unit.** When forced to migrate, rescore about 30 documents. A large disagreement means you have a new feature, and it must be fully retested.
- **Free baselines first:**
  - Lexicon tone: hawkish minus dovish words per 100 words (length-normalised).
  - TF-IDF cosine "rewrite score" against the previous statement.
- **Pre-fixed test ladder:**
  1. Spearman rank correlation (a tradable signal would show roughly 0.15–0.25).
  2. Tercile spread top minus bottom (≥50 observations per bucket; assign by score only).
  3. Bootstrap CI (its width shrinks with √n).
  - Report the number of tests run: 12 tests at 5% give about 0.6 false positives by chance.
- **Result:**
  - A corpus missing 2006–2010 showed a persuasive monotone tercile pattern.
  - The complete corpus (199 observations) showed nothing: max |ρ| = 0.054; CI −1.46% to +0.51% ("no information").
  - **Corpus gaps fabricate patterns; trust formal tests over pretty tables.**
- **Author/regime drift:** feature z-scores jump when the Fed chair changes, so old thresholds go stale. Rebuild results a second way (e.g., a different lexicon): group-level findings held, single-document findings flipped.
- **Only survivor:** post-FOMC return dispersion is about 40% higher (1.66% vs 1.18% daily std). That is volatility, not direction; it's available free from the calendar, and it is untested beyond stage 1.
- **No ground truth:** build a hand-labelled set and measure inter-rater agreement, or pick tasks with checkable answers.

### Ch 17 – Deployable strategy repository
- **Workflow:** research and EDA in notebooks (Colab, LLM-assisted), then modular code in an IDE connected to Git and a private GitHub repo.
- **Three requirements:** secrets out of code; a folder structure separating **logic / config / output**; reporting without a human present.
- **Layout:**
  ```
  repo/
    data/ (.gitkeep, signal_log.csv)      # output only
    strategy/ (__init__.py, data.py, signal.py, notify.py, logging_utils.py)  # logic
    .env, .env.example, .gitignore, requirements.txt, README.md            # config
    run_strategy.py                       # orchestration only, no logic
  ```
- **Run order:**
  1. Parse flags and `load_dotenv()`.
  2. **Gate:** is this an NYSE trading day (pandas_market_calendars)?
  3. **Gate:** is the latest close already logged (idempotency)?
  4. Download only the history needed: 250 calendar days of SPY/BIL/VIXY/^VIX for the 90-day warm-up. Compute costs money on the host.
  5. `calculate_vixy_weights` **unchanged from the backtest**, plus `get_today_snapshot`, which takes the last row and reports the inputs (VIX, its 90-day MA, RV) alongside the weights.
  6. Telegram notify: `requests.post`, `timeout=10`, `raise_for_status`, plain text.
  7. Append the log row.
- **Flags:** `--dry-run` computes and prints but doesn't send or write; prefer it for exploring. `--force` bypasses both gates and is recorded in a `forced` column.
- **Logging:**
  - A notification failure is caught; the log records `telegram_sent=False`. **A failed delivery must never lose the decision.**
  - A single CSV is both the record and the state (date, signal_on, 3 inputs, 3 weights, telegram_sent, forced).
- **Environment:**
  - One venv per project, Python 3.12.
  - `pip freeze` inside the venv: 30 exact `==` pins for 6 direct imports.
  - Pin exactly for deployments, not for libraries. Riskiest pins: yfinance (unofficial API), then pandas/NumPy, and pandas_market_calendars (silent skips).
- **Paths:** imports resolve relative to the script; **relative output paths resolve against the current working directory**. Always run from the repo root.
- **Secrets:**
  - `.env` holds the token, chat ID and API keys and is read into `os.environ`. `.env.example` with placeholders is committed.
  - A private repo is not protection. A committed secret survives in history: revoke it.
  - `.gitignore` must list `.env`, `data/*.csv`, `__pycache__` and the venv **before** any secrets exist, because ignoring a file doesn't untrack it. Verify by editing `.env` and checking Git shows no change.
- **Telegram:** create the bot via BotFather; get the chat ID from `getUpdates` after messaging the bot.
- **Before deploying:** run end to end locally, then commit.

### Ch 18 – Running unattended
- **Laptops fail silently:** sleep, reboots, travel, and needing a person present.
- **Host:** PythonAnywhere paid tier (the free tier has no scheduled tasks and no SSH). Use a scheduled task (a fresh process each run, state kept on disk), not an always-on task.
- **Auth:**
  - A **read-only deploy key** scoped to one repo (ed25519, no passphrase).
  - Avoid PATs (they leak into the remote URL and shell history) and account-wide SSH keys.
  - Verify the SSH greeting names the repo, not your account.
- **Setup:**
  1. Clone, and confirm that secrets, venv and logs did *not* arrive.
  2. Create the venv inside the repo with the same Python version; `pip install -r`; check `pip list`.
  3. Recreate `.env` by hand on the server.
  4. `--help`, then `--dry-run`, and confirm it leaves no trace. Never `--force` here.
- **Scheduling:**
  - The scheduler runs in UTC. The NYSE close is 20:00 UTC in summer and 21:00 UTC in winter, and the script treats the close as final 15 minutes after the bell.
  - **Schedule between 21:15 and 23:59 UTC** so daylight saving never matters. After midnight UTC the date rolls over and Friday's run gets skipped.
  - Command: `cd ~/repo && venv/bin/python run_strategy.py`. This is the **fail-loud** form: without the `cd`, the relative interpreter path fails immediately. The absolute-path form "works" but silently writes the log into `~/data`.
  - Never put bypass flags in the scheduled command.
- **First unattended run:** the alert, the task log and the CSV should all agree. The alert's date is the close used, not the run date. Each machine's same-day guard is independent.
- **Failure drills:**
  - A forced run gets flagged in the log.
  - Missing `.env`: the notification fails inside try/except, while the signal and log row are still written.
  - The host sends **no failure notifications.** The task log holds the return code and traceback.
- **Update loop:**
  1. Change and dry-run locally.
  2. Push.
  3. `git pull` on the server.
  4. `pip install -r` if the pins changed.
  5. Dry-run on the server.
  - A pull doesn't move secrets or installed packages, and server-side edits can't be pushed (read-only key). Never edit on the server.
  - Upgrade one pin at a time, comparing dry-run output before and after.
- **Before real capital:**
  1. A second data source cross-checked against the first.
  2. Retries on downloads.
  3. An **independent "missing-alert" watchdog** (dead man's switch) on separate infrastructure.
  4. A human who reads the logs.
  - Pay for data with stated publication times.

### Appendices
- **A – Asset classes, from October 2007:**
  - SPY MDD −55%, EEM −66%, TLT −48%, HYG −34%, VNQ −70%, GLD −46%, DBC −76%, BIL 0.8%.
  - Crypto since 2019: BTC/ETH volatility above 60%, drawdowns around 77–78%.
  - Operational burden rises from cash and bonds toward FX, crypto and derivatives. Derivatives need contract-level data and rolls.
- **C – Point-in-time data:**
  - Institutional: Compustat PIT, FactSet, LSEG, Bloomberg, CRSP via WRDS.
  - Retail: FMP, EODHD, Tiingo, Polygon/Massive. **Sharadar** (as-reported, includes delisted names, S&P membership) and **Norgate** (delisted names plus historical index constituents) address survivorship bias.

---

## 3. Appendix B checklists, as acceptance criteria (paraphrased)

**Pre-strategy design (Ch 1)**
- [ ] Asset class fits the risk tolerance, with reliable long history available.
- [ ] Holding period defined; data frequency and signal-evaluation frequency match it.
- [ ] Maintenance and verification effort budgeted (API and library churn).
- [ ] Leverage and shorting decided up front, with amplified-loss risk understood.

**GenAI co-pilot (Ch 2)**
- [ ] Context given (what, why, data structures, desired output).
- [ ] Constraints set: no code without permission, one block at a time, no refactoring without asking, git commit before changes.
- [ ] Every output tested against known input/output.
- [ ] No GenAI for core logic you don't understand; datetime and calendar code verified manually; no code you can't explain.

**Data source and vendor (Ch 3)**
- [ ] Tier chosen: free (learning, daily prices), paid (uptime, intraday, fundamentals, real money), institutional (point-in-time), FRED/ALFRED (monthly or quarterly macro only).
- [ ] Vendor checks: docs read → sample compared with a trusted source → known split verified → depth of history verified → complaints and trial reliability checked → costs understood.

**EDA (Ch 4)**
- [ ] `.info()`/`.describe()` checked (dtypes, NaNs, index).
- [ ] Time series plotted for gaps, spikes and staleness, using log scale where the range is wide.
- [ ] Distribution checked (skew, kurtosis; no normality assumed).
- [ ] Relationships checked with scatter, correlation matrix and **rolling** correlation.
- [ ] A specific, falsifiable hypothesis written *last*.

**Data preparation (Ch 5)**
- [ ] Cause of missing data diagnosed, then one remedy chosen (re-download, forward fill short gaps, drop long gaps, align ranges). **No backward fill.**
- [ ] Resampling uses `last` for prices and `sum` for volume and flows; `mean` never for prices.
- [ ] Outliers screened on returns (z or IQR); real extremes kept for time series; winsorising only cross-sectionally; verified against a second source before removal.
- [ ] Return type chosen on purpose (simple for portfolios, log for statistics).
- [ ] Lookahead audit: every mean/std/quantile/rank call is rolling or expanding, **and** a subset recomputation matches the full run.

**Signal processing (Ch 6)**
- [ ] Moments and normality, ADF, ACF/PACF run (no autocorrelation means no filter).
- [ ] Five questions answered: purpose, structure fit, live-safety (Kalman and fractional differencing safe; validate wavelet padding; Fourier offline only), OOS survival, statistical significance.
- [ ] Moving average tried first.
- [ ] Stationarity: ADF on raw → returns → fractional differencing (d from 0.1 in 0.1 steps, minimum passing value), with autocorrelation gain verified.

**Strategy evaluation (Ch 7)**
- [ ] Trailing returns read over several windows (1/3/5/10Y) with base effects in mind; calendar years checked for clustering, recency and design-consistent worst years.
- [ ] Paired t-test and bootstrap CI on ΔSharpe run, with Bonferroni across variants.
- [ ] Classified: worse → reject; better → OOS plus full friction backtest (no deployment yet); not significant → continue only if rationale, point estimate and structural advantage are all positive.
- [ ] Decision documented.

**Backtesting (Ch 8)**
- [ ] Defences against overfitting, survivorship, snooping, lookahead and ignored costs (edge must survive **5 bp one-way**).
- [ ] Trades lagged at least one bar after the signal; idle cash earns T-bill yield; no fractional-share assumption; pooled cash with sells before buys.
- [ ] Library actively maintained; its metric source code read (arithmetic vs geometric, rf handling); adjusted prices used; raw returns extracted and evaluated independently.

**Out-of-sample (Ch 9)**
- [ ] Gate decided (fixed vs refit parameters).
- [ ] Criteria preregistered as binary rules.
- [ ] Train/validation/holdout split (two-way only if regimes are scarce).
- [ ] Holdout run exactly as preregistered; judged only against the rules ("would I have decided this beforehand?").
- [ ] Ambiguous results → regime, signal-frequency, rolling and parameter-sensitivity diagnostics.
- [ ] Clean diagnostics → accept with caveats. Failed → bug fix and rerun is allowed, otherwise start fresh with new data.
- [ ] Final holdout run once. No new metrics, period selection or benchmark changes.

**Walk-forward (Ch 10)**
- [ ] WFA only if parameters are data-fitted, regime-sensitive, and the data has enough regime variation; otherwise OOS plus regime-conditioned analysis.
- [ ] Lookahead trap: cutoff = test start − one full target horizon, with no label overlap verified.
- [ ] Expanding vs rolling decided by the questions (data <5 years/fold → expanding; theory vs empirical; regime length; structural evolution) or by running both.
- [ ] `periods_per_year` matches the rebalance frequency.
- [ ] Diagnostics: weight chart, prediction chart, coefficient agreement *across configurations*, return-when-buy vs unconditional.
- [ ] Patterns read across folds, not single t-stats.
- [ ] Verdict (stable / unstable → start fresh / mixed → trust agreements); documented; iterations disciplined; a spec change gets a fresh WFA.

**Backtest forensics (Ch 11)** — failing any check means stop and investigate:
- [ ] Sharpe ≤ 2.0 (daily or monthly), or else lookahead checked first.
- [ ] Win rate ≤ 65% unless the strategy sells options; profit factor checked.
- [ ] |MDD| ≥ 0.5 × CAGR.
- [ ] Top 10% of winning periods < 50% of profit.
- [ ] Positive in ≥ 60% of rolling 12-month periods (3-year windows give the clearest read).
- [ ] Plus a code audit: shift, normalisation, resampling, ML preprocessing.

**Forecasting models (Ch 12)**
- [ ] Stationarity → order selection (consistent with ACF/PACF) → walk-forward one-step-ahead refits → trading signal vs buy-and-hold **without costs first**.
- [ ] Screened for the five tutorial errors.
- [ ] Hit rate exceeds 50% ± 2·√(0.25/N).
- [ ] ACF/PACF shows real structure before any model is fitted.

**Strategy review (Ch 13)**
- [ ] Knockout test for every component and gate.
- [ ] Benchmark against the strategy's own universe held passively (e.g., equal weight), as well as the broad index.
- [ ] Success criteria from the objective; return and risk evaluated together.
- [ ] Rerun after costs (watch turnover).
- [ ] Sweep metric chosen in advance; plateau preferred; no tuning of edge-rising parameters.
- [ ] First-release economic data and publication lag respected; revision gap measured.
- [ ] Full system defined (universe, entry, sizing, capital allocation, tie-breaker).
- [ ] Stops' costs understood; momentum's crash risk planned for.
- [ ] Strategy matched to the regimes it targets; method substitutions disclosed; individual trades inspected.
- [ ] Capital averaged in over 3–4 months on a fixed schedule.

**Machine learning (Ch 14)**
- [ ] Four gates passed with evidence: interactions (theory), non-linearity (residual structure), data (rows after splits), interpretability.
- [ ] Split first; every transformation fit on training data; suspiciously good results treated as leakage; OOS/WFA mandatory.
- [ ] Target aggregated, aligned with the decision, thresholded above costs. Features relative and non-redundant.
- [ ] Imbalance handled with precision/recall/confusion matrix, class weights, threshold, probability as signal.
- [ ] Non-stationarity handled (stationary features, regime feature, rolling retraining).
- [ ] Maintenance plan: feature and prediction drift monitors, written retraining policy, baseline running in parallel.

**ML in practice (Ch 15)**
- [ ] Target passes the five criteria.
- [ ] Monitored assets separated from traded assets (two price tables).
- [ ] Chronological split; purge row removed; `TimeSeriesSplit` inside training; test set untouched during tuning.
- [ ] Gate 1: importance makes economic sense.
- [ ] Gate 2: logistic vs RF on AUC **and** on lift at a matched flag rate, plus AutoML cross-check.
- [ ] Gate 3: count positive *events* in test.
- [ ] Gate 4: beats the simplest fixed alternative (static blend) on return, drawdown and Sharpe.

**Text / LLM signals (Ch 16)**
- [ ] LLMs used on text only.
- [ ] Five decisions written before scoring (document type, release time, horizon, asset, action).
- [ ] Prompt treated as a parameter, frozen before return tests, never tuned on returns.
- [ ] Repeat-scoring stability measured (spread, modal share).
- [ ] Provider, model, prompt and temperature versioned together; rescore on any change.
- [ ] Free baseline (lexicon) beaten.
- [ ] Test plan fixed: rank correlation → group spread → bootstrap CI; number of tests reported.
- [ ] Formal tests trusted over tables.
- [ ] Corpus checked for gaps.
- [ ] Rebuilt a second way.
- [ ] Reproducibility not mistaken for validity.
- [ ] Author or regime shifts checked.
- [ ] Ground truth via human labels or checkable tasks.

**Deployable repository (Ch 17)**
- [ ] Logic, config and output separated; entry script contains no logic; validated function not rewritten.
- [ ] Inputs reported beside outputs; minimal history fetched; no research-only dependencies.
- [ ] Guards: market-closed stop, already-logged stop; `--dry-run` preferred over `--force`; alert-sent status logged.
- [ ] Env frozen inside the venv with exact pins (watch pandas, NumPy, data and calendar packages); upgrades deliberate.
- [ ] No committed secrets; `.env` plus committed `.env.example`; `.gitignore` in place before secrets exist; verified.
- [ ] Run from repo root; output location verified.
- [ ] Local end-to-end run with real credentials; alert received and logged; `.env` and CSV absent from the commit.

**Deployment (Ch 18)**
- [ ] Always-on host with scheduler and SSH.
- [ ] Read-only deploy key verified.
- [ ] Clone verified to exclude secrets, env and output.
- [ ] Env rebuilt in-repo, same Python, package list matches.
- [ ] Secrets recreated by hand (never shown on screen).
- [ ] Dry run leaves no trace.
- [ ] Schedule: explicit time-zone conversion anchored to the close, DST-safe window, `cd`-then-relative-interpreter fail-loud command, no bypass flags.
- [ ] First run: alert, task log and record agree.
- [ ] Failure drills: forced run flagged; missing credentials still log the decision; task log known as the failure source.
- [ ] Fixed update sequence; never edit on the server; one pin at a time with before/after dry runs.
- [ ] Before real capital: second data source, download retry, independent missing-alert watchdog, routine log review.

---

## 4. Components a hedge-fund system should have per this book

### 4.1 Modules and interfaces

| Module | Responsibility | Key interface / contract |
|---|---|---|
| **data.ingest** | Vendor adapters (yfinance, FMP/Polygon, FRED/ALFRED first-release vintages); rate-limit handling, retries, second-source cross-check | `get_prices(tickers, start, end, adjusted=True) -> DataFrame[DatetimeIndex × tickers]`; returns raw *and* adjusted series; logs vendor, version and download date |
| **data.store** | Parquet cache with date-stamped files, refresh flag, immutable snapshots for reproducibility; later SQLite/Postgres | `load_or_download(key, refresh=False)` |
| **data.validate** | Inception dates and binding constraint, NaN/zero/negative counts, calendar alignment (reference calendar, `join(how=...)`), placeholder detection, outlier *screens* on returns, split/dividend sanity | Returns a QA report; blocks the pipeline on failure |
| **data.pit** | Point-in-time handling: first-release vs revised series, publication-lag shift, revision-gap report, universe membership by date (survivorship-free) | `as_of(series, date)`; universe rules fixed *before* performance is seen |
| **features** | Causal rolling and expanding transforms only: returns (simple vs log), rolling vol (annualised), MA/EMA, z-scores (expanding or rolling), fractional differencing, rank features, regime features | Every function causal; unit test asserts subset-recompute equals full-run values; diagnostics (moments, ADF, ACF/PACF) available |
| **filters** | MA (default), Kalman (state estimation), ARIMA baseline; batch filters (Fourier, wavelets) flagged research-only | Edge-stability test (add k days, measure revision of past outputs) required before live use |
| **signals / strategies** | Pure functions from features to **target weights** | `generate_weights(prices, params) -> DataFrame[dates × assets]`: rows sum to 1, no NaN, no negatives (unless shorting is explicit); sparse rows only on change; params passed in, never global |
| **portfolio** | Combining strategies; vol-targeted sizing; capital averaging-in schedule; treating each strategy as an asset class within the whole book | Book-level weights; correlation and drawdown of the combined book |
| **risk** | VaR/CVaR, drawdown monitors, concentration, regime gates (canary-style), exposure caps (e.g., 20% hedge cap) | Pre-trade checks; risk report alongside each run |
| **backtest** | VectorBT/bt harness: adjusted prices, separate commission and slippage (default 10 bp + 5 bp), whole shares, cash sharing with sells before buys, cash in a T-bill ETF, gross and net runs | `run(weights_csv, prices, costs) -> daily returns series` (only returns leave the engine) |
| **evaluation** | Own metrics library (authoritative): CAGR, vol, MDD and drawdown table, Sharpe (method stated), Sortino, Calmar, Ulcer/UPI, IR, trading stats, rolling 3-year beat-rate, monthly resampling; paired t-test, bootstrap ΔSharpe, Bonferroni; three-bucket classifier | `calculate_performance_metrics(returns, bench, periods_per_year)` |
| **validation** | OOS holdout manager (preregistration doc, frozen splits, access log), WFA engine (horizon-purged cutoffs, expanding and rolling, coefficient/prediction stores, diagnostics), parameter-sensitivity heatmaps and neighbour tests, knockout tests, passive-universe benchmarks, regime and event studies | Experiment registry and **strategy graveyard** with every variant, hypothesis and result |
| **forensics** | Automated red-flag checks (Sharpe >2, win rate >65%, \|MDD\| < 0.5·CAGR, top-decile profit concentration, rolling consistency), mean≈0/std≈1 normalisation detector, shift and resample lint, flawed-vs-correct comparison | Gate before any strategy is promoted |
| **ml** | Four-gate workflow, leak-free pipelines (split → fit on train → transform test), `TimeSeriesSplit`, purge rows, class weights, matched-flag-rate lift, permutation importance, AutoML as locator only; logistic baseline always run | Model card plus feature and prediction drift monitors; written retraining policy |
| **nlp / llm** | Corpus builder (timestamps, gap audit), lexicon and TF-IDF baselines, LLM scorer with versioned (provider, model, prompt, temperature), repeat-scoring stability, regime-drift z-scores | Scores are features only; must beat the free baseline |
| **execution** | Converts the last weights row into orders (signal at close t, trade next open or near close); whole-share rounding; broker API later | Idempotent per trade date |
| **live runner** | `run_strategy.py` orchestrator: flags (`--dry-run`, `--force`), trading-calendar gate, already-logged gate, minimal data fetch, unchanged validated signal function, snapshot of inputs and outputs | Exit code 0/non-zero; never contains strategy logic |
| **monitoring / alerts** | Telegram/email notifier (timeout, raise_for_status, wrapped in try/except), CSV/DB decision log (date, signal, inputs, weights, alert_sent, forced), task-log review, independent dead-man's-switch watchdog, live vs backtest tracking, strategy health tests at least yearly, baseline-vs-ML gap tracking | Notification failure never blocks logging |

### 4.2 Data flow
`ingest → store (parquet snapshot) → validate → PIT alignment → features (causal) → [filters] → signals → target weights CSV → portfolio / risk overlay → backtest (gross and net) → returns → own evaluation → statistical tests → OOS / WFA / forensics → promotion decision (documented) → live runner (same signal function) → execution → decision log → alerts → monitoring and health tests → feedback into research (new project with fresh holdout, never silent edits).`

### 4.3 Repo structure and automation (Ch 17–18)
- **Research:** notebooks in a research folder, never deployed. Each production strategy is its own small repo (or package) with `strategy/` (logic), root config files (`.env`, `.env.example`, `requirements.txt`, `.gitignore`, README), `data/` for output (gitignored CSVs plus `.gitkeep`), and an orchestration-only entry script.
- **Environment:** one venv per project; exact pins from `pip freeze` inside the venv; Python version fixed and matched on the server.
- **Secrets:** environment variables via dotenv; never committed; recreated by hand on the server.
- **CI/CD-like loop:**
  1. Local change and dry run.
  2. Commit and push.
  3. Server `git pull` with a read-only deploy key.
  4. `pip install -r` if the pins changed.
  5. Server dry run.
  - One dependency change at a time, comparing before and after outputs.
- **Scheduling:**
  - Scheduled jobs in UTC, after the close plus a buffer, in a DST-safe window (21:15–23:59 UTC for NYSE), never after midnight UTC.
  - Fail-loud command (`cd repo && venv/bin/python run_strategy.py`); no bypass flags.
  - Idempotent runs guarded by the trading calendar and the log.
- **Production hardening before capital:**
  - Paid data with known publication times plus a second source cross-check.
  - Download retries.
  - External heartbeat or missing-alert watchdog.
  - Human log review.
  - Optionally redundant hosting.

---

## 5. Top 15 principles (ranked)

1. **Lookahead is the cardinal sin.** For every input on date T, ask whether it was knowable before acting. Shift signals, use expanding or rolling statistics only, use first-release data plus publication lags, purge forward-label overlaps, fit preprocessing on training data only, and run subset-recompute tests.
2. **Preregister success criteria and decision rules before seeing results.** Treat the verdict as binary; never add metrics, periods or benchmarks afterwards.
3. **Touch the holdout once.** Iterate only on validation data, one change at a time, logged in a strategy graveyard, at most 3–5 iterations. A failed holdout needs *new* data.
4. **Simple baselines are the bar.** MA before Kalman; logistic before RF/GBM; a static blend or equal-weight own-universe basket before any timing model; a lexicon before an LLM. Complexity must beat them out of sample, net of costs.
5. **Most differences are statistically inconclusive.** Use paired t-tests and bootstrap CIs, Bonferroni across variants, and the three-bucket rule. Years needed ≈ (2.8/ΔSharpe)².
6. **Costs and turnover decide reality.** Model commission and slippage separately; an edge that dies at 5 bp one-way isn't an edge. Watch turnover (Bollinger and BTC were killed by costs).
7. **Prove every component does work.** Use knockout tests and passive-universe benchmarks; read parameter sweeps by shape (a plateau, not a peak) and deploy the plateau centre.
8. **Understand behaviour, especially downside.** Look at drawdown distribution, Ulcer/UPI, rolling 3-year beat-rate (>60%), regime and event studies; match the strategy to the regimes it is built for.
9. **Results audits are necessary but not sufficient.** A flawed backtest can pass every red-flag metric; audit the code too.
10. **Data integrity first.** Adjusted vs raw prices used correctly, survivorship-free point-in-time universes, rules fixed before looking, causes of missing data diagnosed, cached immutable snapshots, enough history (≥1 full cycle).
11. **Diagnose the data before modelling.** Moments, ADF, ACF/PACF. With no autocorrelation, no filter or forecaster helps. Level correlation is not directional skill.
12. **Use causal tools in production.** Batch filters rewrite history at the right edge; test edge stability before live use.
13. **Deploy the exact validated function.** Wrap it in orchestration, guards and logging; never re-implement the logic for production.
14. **Fail safely and loudly.** Idempotent, calendar-aware runs; notification failures contained; a decision log that survives every failure; commands that break visibly when misconfigured; an independent watchdog.
15. **Reproducibility hygiene.** Exact-pinned environments, versioned data snapshots, versioned model or prompt "units" (provider, model, prompt, temperature), secrets out of Git, and every decision documented so it can be audited later.
