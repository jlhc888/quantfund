# Digest: *Algorithmic Short Selling with Python*, 2nd ed. (Laurent Bernut)

Source: all 10 chapters plus the preface (about 124k words), checked against the companion notebooks (Ch3-10). The 2nd edition is a full rewrite of the 1st. Some 1st-edition topics have been replaced:
- The scale-out/stop-loss chapters are gone. Sizing is now continuous, driven by the signal.
- The "concave/convex/constant equity-curve sizing" idea now lives in the **`risk_appetite` drawdown oscillator** (Ch8/9).
- The **common sense ratio** now appears as `profit_ratio * tail_ratio` (Ch9).

All code below is paraphrased or condensed. Parameter defaults are the book's own.

---

## 1. Book thesis in 5 bullets

1. **Work in relative prices: price / benchmark, in fund currency.** Absolute long/short ("L/S 1.0") is correlated with the market and lags it. Only a few names make absolute lows, and those are crowded. Relative series always give you about half the index as candidates on each side, low correlation, cheap borrow and early entries.
2. **Regime first, then fundamentals.** Sort every stock into bull, bear or inconclusive using a blend of regime methods (breakout, turtle, MA crossover, fractal higher-highs, floor/ceiling). Only short stocks already in a bear or sideways relative regime. Fundamental work then explains *why* a stock is falling; it does not try to predict that it will.
3. **The edge is a number.** Gain expectancy = W·avg_win − (1−W)·|avg_loss|. It splits into a signal module (win rate) and a money-management module (win and loss sizes). Every strategy is either trend following (right skew) or mean reversion (left skew), and the type is set by how you *exit*.
4. **Money is made in the money-management module.** What matters is position sizing, exposure control (gross, net, net beta, concentration) and a drawdown-driven risk-appetite oscillator, much more than stock picking. Leverage is derived from a maximum-drawdown tolerance; it is never an input.
5. **Survival beats optimisation.** Allocate across strategies by how each one fails: mean reversion collapses suddenly, trend following bleeds slowly. Sophisticated mean-variance-family allocators make stress losses worse. Debug the trader as well as the code: keep a journal that records missed trades and overrides, plus psychology.

---

## 2. Chapter by chapter

### Ch1 – The Stock Market Game
- Markets are complex, infinite, random games. **The goal is to stay in the game**, which means keeping gain expectancy positive. Simple heuristics beat complexity: "cut losers short, let winners run."
- **Signal outcome matrix:**
  - Adding filters to remove false positives creates **false negatives** (over-filtering).
  - Structural or crowded shorts are an example of over-filtering. High-dividend value traps are an example of false negatives (blind spots).
- Among stocks that have topped relative to the index, you cannot tell future losers from sideways "freeloaders" in advance. Deal with them afterwards, through exits and time stops.
- Algorithms suit short selling:
  - they process lots of data;
  - they remove emotion;
  - they enforce sizing and risk rules;
  - they let you run many uncorrelated strategies.
- **Short selling is a risk-management exercise, not a stock-picking contest.**

### Ch2 – 10 Myths
Mostly narrative. Points useful to a system designer:
- **Short-squeeze preconditions:** heavily shorted *and* thinly traded, *and* selling pressure exhausted. Penny stocks (down 90%+ from peak, heavily shorted) are binary. Do not short them; play squeezes from the long side.
- Lendable borrow is typically **3-5% of free float**. All S&P 500 shorts could be covered in under 4 days, so shorts don't crash prices. Short profits come from **riding institutional liquidation**.
- Regulatory constraints the execution layer must model:
  - uptick rule;
  - SSR: a −10% move from the previous close triggers restrictions;
  - locate/borrow-before-sell requirements;
  - short-sale bans in some jurisdictions.
- Shorting relative underperformers is *non-confrontational*: defensive companies expect to lag in bull markets.
- Practise the short side during bull markets, because the skill fades if unused. "Structural shorts" are rarely profitable because of liquidity, market impact and borrow.

### Ch3 – Absolute vs Relative Long/Short
**Relative series (core transform):**
```
rX = X / FX[ccy]                       # X in {Open, High, Low, Close}; FX='local' -> 1
rebase=True : rX = rX / BM * BM[first valid]   # fixed start date: keeps "memory", needs restatement on changes
rebase=False: rX = rX / BM * mult              # rolling windows: lightweight, "amnesiac"
relative log return = log r_stock − log r_bm ; cumulative = exp(expanding_sum) − 1
```
- **Pitfall:** the book's `rel_fx` always divides by the currency column. That is right for USDJPY-style quotes but wrong for EURUSD-style quotes, which need multiplying. Normalise all currency pairs to "units of local per 1 fund currency" before building relative series.

**Breadth and regime counting:**
- Regime is +1 when the price equals its 252-day rolling max, −1 when it equals the 252-day min, then forward-filled.
- `%bulls` and `%bears` count the share of the universe in each state. The average regime is an equal-weight breadth measure.
- Absolute series swing between 80-90% bullish (correlated with the market).
- Relative series stay between 40-60% in each camp. There are always roughly as many underperformers as outperformers, and in narrow, megacap-led markets there can be more.

**Sector rotation:**
- Average each stock's relative regime by GICS sector.
- **Rotation indicator = mean(Consumer Discretionary, IT relative regimes) − mean(Staples, Utilities relative regimes).**
- The relative version leads the market: it peaked in 2007 and bottomed early in 2009. The absolute version lags.
- When the rotation indicator turns negative, move to defensive positioning. You can often keep the same stocks and just swap sides.

**Ten reasons to prefer relative series:**
1. A steady supply of ideas on both sides.
2. Focus shifts to sector rotation instead of timing tops and bottoms.
3. Low correlation with the market.
4. Lower volatility through diversification.
5. Cheaper borrow: names stay close to general collateral, and you avoid crowded or callable names.
6. Scalability.
7. Non-confrontational.
8. Currency adjustment puts everything in one unit.
9. Stop levels are invisible to stop-hunting algorithms, but stops must then be managed synthetically.
10. You **lead** the absolutists. The decay sequence is: lag competitors → lag the industry → lag the sector → lag the index → fall in absolute terms.

**Other rules and tools:**
- Use the same series and signals for longs and shorts; the two books mirror each other.
- Survivorship-biased constituent lists, such as today's Wikipedia S&P list, bias results *against* shorts, so short backtests are conservative. Use Norgate data for production.
- `returns_table`:
  - log returns summed over 1D, 1W, 1M, 3M, 6M, 1Y, 2Y, 3Y and Max, then exp−1;
  - `range_Nd = (last cumsum − min)/(max − min)` over N days, a 0-1 measure of where the price sits in its range;
  - show as a heatmap for triage.
- Workflow: **triage → fundamental research ("why?") → decision.** "The market is always right."

### Ch4 – Regime Definition (the signal core)
Defaults: `st, lt, xlt = 20, 50, 100`; breakout list [20, 50, 100]; SMA/EMA 20/50; data from 2015; download batches of 51. Every method is computed on **both absolute and relative** OHLC.

| Method | Rule |
|---|---|
| **Breakout** | +1 if High == rolling(n).max(High); −1 if Low == rolling(n).min(Low); else NaN, then ffill. Typical n = 252/100/50. It lags, so add a **time exit**: halve the position if no new high/low after n/2 bars. |
| **Turtle** | `lt` breakout gives direction, `st` breakout acts as the trailing stop: +1 if both = +1, −1 if both = −1, else 0. (The original Turtles entered on 50-day and exited on 20-day.) More turnover; poor in choppy markets. |
| **MA crossover** | sign(MA_st − MA_lt). EMA uses `ewm(span, min_periods=span)`. |
| **Fractals (swings)** | avg_px = mean(H, L, C), which is better than Close alone. Level-1 low: px ≤ px[+1], px < px[−1], px ≤ px[+m], px < px[−m] with m = min(2, lvl). Highs are found by negating the series. Level n+1 is computed on the alternating series of level-n swings; enforce alternation between highs and lows. **Parameter-free**, works across timeframes and asset classes. Level 1 = noise/supply-demand, L2 = minor inflections (swing trading), L3 = regime changes (trend following), L4 = structural trends. Higher levels are confirmed **months later**. `fractals_dates` records `_fc` (fractal value at discovery) and `_chg` (price on the bar that confirmed it). |
| **Higher highs / lower lows** | Bearish needs a lower low *then* a lower high, in sequence. The regime holds until the opposite pattern appears. Reference level = the swing `shft=2` back (the penultimate one) for stability. Regime = sign(Close − reference). It gives natural stops (the higher low for longs, the lower high for shorts) and counter-trend entries. Weight lower levels more to cut lag. |
| **Floor / ceiling** (author's favourite, used as the production default) | Only one condition flips the regime. Bearish: a swing high below the prior peak (a "ceiling", the right shoulder). Bullish: a swing low above the prior trough (a "floor"). Exceptions: *conservative* mode flips back if price crosses the ceiling/floor; *aggressive* mode anchors on the discovery swing. Only two regimes; sideways is treated as a pause. Implementation: `sign(Close.rolling(2).mean() − level)`, where level = `_chg` (most nervous) / `_fc` / fractal price (production default). Stable, with little whipsaw. |

**Composite score (wisdom of crowds; no single best signal):**
```
fractal level weights {1:.1, 2:.4, 3:.3, 4:.2}  -> HiLo_FC, HiLo_HH blends
method weights: BO20 .1, BO50 .2, BO100 .1, TT20/50 .2, SMA20/50 .2, EMA20/50 .2, HiLo_HH .25, HiLo_FC .25
blend = Σ w·regime / Σ w         (weights ≤ 0 count as weight 1)
score_abs, score_rel, score (all 16) ∈ [−1, 1]
```
- Multiply the score by a position size to get **strength-adjusted sizing**.
- Mean-reversion or counter-trend signals could also be added to the blend.

**Data and production practice:**
- Store one dataframe per ticker in ArcticDB (local LMDB, one library per universe).
- Build a **last-row snapshot table** sorted by score: bottom-N become short research candidates, top-N long candidates.
- Average `score_rel` by sector to chart sector rotation.
- In production, recompute fractals on each new bar and **diff the new last-row snapshot against the previous one**. Any change means a new fractal or regime event. This is cheaper and more accurate than `fractals_dates`.
- Multi-timeframe: resample 1-minute bars (closed left, label right) up to daily or weekly. On SPY, 5-minute fractal levels 5-6 match daily levels 3-4, discovered on the same day at the same price. So fractals "fold" across timeframes, and you can locate the intraday bar that triggered a daily regime change.

### Ch5 – The Trading Edge Is a Number
```
arithmetic E   = W·avg_win + (1−W)·avg_loss                 (avg_loss < 0)
geometric  E   = (1+avg_win)^W · (1+avg_loss)^(1−W) − 1
Kelly f        = W/|avg_loss| − (1−W)/avg_win               (use 1/3–1/2 Kelly)
gain-to-pain / profit ratio = Σ profits / |Σ losses|  (rolling and cumulative; must be > 1)
tail ratio     = |quantile(1−p)| / |quantile(p)|, e.g. p = 5%, clipped to ±limit
```
- Three kinds of edge:
  - technological: the plumbing is the hard part;
  - informational: arbitraged away fast;
  - **statistical**: persists, because it is about "how" you trade, not "what".
- **Ratios like Sharpe and Sortino only matter once expectancy is positive.**
- Demo strategy:
  - long if `score_rel` > 0.5, short if < −0.5, otherwise flat;
  - **shift(1)** so the trade happens the next day;
  - returns = relative log return × shifted position.
- Use **two windows**:
  - a long window to prove the strategy makes money over time;
  - a short window (the book uses 100 days) to track the strategy's cycles, which feeds asset allocation. Cut exposure when the short-window edge fades, for example in sideways markets.
- The "51% win rate" idea is a myth: LTCM had a very high win rate. **Entries are overrated.** Use probabilities twice:
  1. selection: short only stocks in sideways or bear regimes;
  2. entry: short **when a bear-market rally rolls over**, not on breakdowns as long traders buy breakouts.
- Exits turn paper profits into real ones. Plan for three outcomes: up, down, and nowhere (freeloaders that waste time).
- **Trend following:**
  - win rate 30-50%, mode in the loss region, right skew;
  - few big winners, cyclical returns, low turnover;
  - risk metric: gain-to-pain ratio. The Turtles made fortunes with about a 30% win rate.
- **Mean reversion:**
  - win rate above 50%, left skew, high turnover;
  - stops are ineffective;
  - dies at regime changes and tail events;
  - slow recovery; risk metric: tail ratio.
- **Pairs trading (within-sector mean reversion):**
  1. Engle-Granger `coint` p < 0.05 over 3 years within each GICS sector, plus pairs with the benchmark. This gave 688 pairs.
  2. Run ADF tests on the OLS hedge-ratio spread *and* on the price ratio; keep pairs whose average p-value ≤ 0.05. About 160 remain.
  3. z = (x − rolling mean_t)/rolling std_t (ddof 0), for t ∈ {20, 40, 60, 80, 100}, on both spread and ratio.
  4. Simulator: when flat, z > +entry → short the spread, z < −entry → long; exit a long when z > −exit, a short when z < +exit.
  5. Grid search: entry 1.7-3.0, exit 0.1-1.5, ranked by Sharpe (√252). Best region was **entry ≈ 1.7σ, exit ≈ 1.2σ**. Extremes above 2σ did worse: take frequent small inefficiencies and close early.
  6. Pitfalls: overfitting to one pair, no costs or dividends. **Stop trading a pair when stationarity breaks.** Retest periodically; benchmark pairs are unstable. Pair-specific "overfit" may be acceptable because the behaviour being traded is pair-specific.

### Ch6 – Position Sizing
**Four bad sizing habits ("four horsemen"):**
1. **Illiquidity.** Liquidity is the currency of bear markets. You have hit capacity when you start passing up trades because of market impact ("capacity sets in when inertia creeps in").
2. **Averaging down.** This is a martingale. It worsens three of the four expectancy variables, and comes from anchoring on entry price.
3. **"High conviction" sizing.** Size because it feels good. Professionals express conviction *in units of risk* instead.
4. **Equal weight.** It ignores beta and volatility, which then reappear in portfolio volatility.

Haghani's 60%-biased coin experiment: 28% of finance professionals went bust. **Sizing links financial and emotional capital**, and psychology beats maths, so use fractional Kelly.

**Universal sizing formula:**
```
target_mv   = pct · NAV · signal            (signal continuous in [−1,1])
shares      = target_mv / fraction          fraction ∈ {price | price·dsl | price·vol | vol}
target_lots = floor(|shares|/lot)·lot·sign  (always round DOWN = conservative)
trade       = target_lots − current_lots    (continuous re-sizing each bar)
commission  = |trade·price_fx| · com_rate
```
- Worked example: NAV $1M, 2% allocation = $20k.
  - Fixed %, price $10: 2,000 shares.
  - Fixed risk, 10% stop ($1): 20,000 shares.
  - Volatility, 2×ATR = $0.75: 26.6k shares, rounded down to a lot.
- The 2nd edition replaces the 1st edition's scale-out approach with **continuous sizing from the signal**.
  - Advantages: nimble, responsive to risk.
  - Disadvantages: higher costs; average cost drifts toward the latest price (FIFO accounting).
- Sim defaults: K = $1M, lot = 100, commission 0.1%.
  - Fixed %: [2, 5, 10, 20]%.
  - Fixed risk: [0.5, 1, 2, 5]% with a 10% stop distance.
  - Volatility: annual targets [5, 10, 15, 20]%, converted by **daily target = annual/√252/√N_tickers**, with vol measured over n = 21 days.
- Volatility measures:
  - log-return std;
  - price std/price;
  - **ATR/close**, where ATR = rolling mean of (max(H, C_prev) − min(L, C_prev)). ATR gives the lowest and most stable numbers, so the largest positions.
  - Traditional stops sit at 2-2.5 ATR or std. With continuous re-sizing, 1 unit is enough.
- **The 2% rule:** a trend system with about a 1/3 win rate routinely has 10 losses in a row, and 25 is plausible. At 2% risk per trade that means 30-50% drawdowns. In the sim, **5% fixed risk wiped out capital**.
- **Kelly as both signal and size:**
  ```
  per rolling window (33, 50, 100 days of daily relative log returns):
  W = #wins/n ; R = avg_win/|avg_loss| ; f = max(W − (1−W)/R, −1)
  f_avg = mean(f33, f50, f100);  target_mv = NAV · f_avg
  ```
  - Kelly drops to about 0 in trendless markets (Renault), which fixes trend-following give-backs.
  - It produced the best NAV, but gross exposure reached 3.5× when unconstrained. Its drawdown was *not* the worst; fixed-risk 5% was.
  - Optimal f (Vince) depends on the worst historical loss, but the worst loss is yet to come.
- Exposure definitions (short MV is negative): `gross = (L − S)/NAV`, `net = (L + S)/(L − S)`.
- **Pitfall the book flags on purpose:** its simulator contains look-ahead bias, because P&L is computed after re-sizing on the same bar. Fix: compute today's P&L with *yesterday's* position, then trade. Shift signals by one bar.

### Ch7 – Refining the Investment Universe
**Short-side liquidity is about the exit.** Holders who sell after a beating don't come back, so you cover into thinner liquidity than you sold into.

**Universe filters:**
- **ADV (average daily traded value) well above $1M.** Avoid small caps: scarce borrow, small float, squeezes.
- **Exclude crowded shorts: borrow utilisation (borrow taken ÷ lendable supply) above 50%.** Ch8 tightens the portfolio-level guide to keep utilisation below 40%.
  - Days-to-cover (short ratio) only fuels squeezes for a day or two.
  - Short % of float is more informative. The S&P average is about 3.5%, roughly 3.4 days to cover.
- Avoid hard-to-borrow or **callable** borrow: recalls cause squeezes, and HTB fees eat returns.
- Crowded shorts behave as *low beta* in market pullbacks, because no institutional longs are left to sell. They don't hedge your longs when it matters.
- **Avoid shorting companies with active buybacks** (deep pockets). Buybacks are procyclical and disappear in corrections.
- **High dividend yield = fertile, low-conflict shorts:** ex-growth value traps, typically Utilities (5-year average yield about 3.3%) and Staples (about 2.8%).
  - Shorts pay the dividend through the ex/record date. Keep a **dividend calendar** and be careful around record, payment and earnings dates.

**Fundamentals answer "why is it falling?"** There are three buckets:
1. Temporary mispricing or consolidation: trim the dead money and recycle capital.
2. Sector rotation (several names in a sector weakening together): switch sides.
3. Stock-specific problems: this is the job for fundamental analysis (value traps, real structural shorts).
- Sell-side tells: stale earnings models and "buy for long-term investors" language.

**Valuation:**
- Never short on rich valuation alone. Short when **earnings momentum decelerates** (multiple compression; watch the gap between trailing and forward PE).
- High P/B plus growth funded by debt or equity issuance = a fragile balance sheet. Never hold highly leveraged longs into a bear market.
- Use sector *medians*.

**Beta:**
- `beta = cov(r_i, r_bm)/var(r_bm)` on log returns, over a **36-month window**, recomputed at month-ends and forward-filled into the database.
- High beta: Tech, Consumer Cyclical. Low beta: Utilities, Staples.
- Regime playbook: in a bull market, long high beta / short low beta; in a bear market, **keep the same stocks and swap sides**.
- Top-5 minus bottom-5 beta, rebalanced monthly, is too volatile to invest in.
- **Beta momentum:** stocks with the largest beta increases underperform; those with falling beta outperform. So go long falling-beta names, short rising-beta names. This contradicts CAPM.
- **Inverse-beta sizing:** w_i = base_risk/β_i. Example: β 1.25 and 0.8 at 0.5% give 0.4% and 0.625%. A beta-neutral book with high-beta longs and low-beta shorts has *negative* net exposure. So books with net exposure near 0 often carry a residual bullish beta tilt.

### Ch8 – The Long/Short Toolbox
**Four risks:**
- liquidity;
- correlation ("the only thing that rises in down markets");
- volatility (whipsaws);
- performance: drawdown magnitude, frequency and duration.

**Four levers:**
- **gross** (how much);
- **net** (apparent direction);
- **net beta** (residual direction);
- **concentration** (fragility).
- Plus exchange and sector exposure.

```
MV = position·price ; NAV = cash + ΣMV
gross = Σ|MV|/NAV ; net = ΣMV/NAV ; net_beta = Σ(MV·β)/NAV
```

**Gross exposure:**
- Prime brokers cap leverage at about 3-4×.
- Left-skewed strategies are tempted to lever up, then blow up. Example: the August 2007 quant crash, when crowded pairs were forced to deleverage together.
- Disorderly deleveraging is where drawdowns happen.
- One famous fund's rule: −5% year-to-date drawdown → cut AUM 50%; −7.5% → go to 0.

**`risk_appetite` drawdown oscillator** (the book's "convex oscillator", which replaces equity-curve concave/convex/constant sizing):
```
running_max = equity.expanding().max()   (or rolling(dd_window), e.g. 126/250)
dd          = equity/running_max − 1                      (≤ 0)
norm        = 1 − min(dd / max_dd_tol, 1)                 (max_dd_tol negative; 1 at peak, 0 at tolerance)
smooth      = EWM(norm, span=20)
power       = {aggressive: min/max (<1, convex: re-risk fast),
               conservative: max/min (>1, concave: re-risk slowly), linear: 1}
risk        = min_risk + (max_risk − min_risk) · smooth**power
```
- Suggested gross bands: **multi-strategy 50-100%, single strategy 40-60%.**
- Demo settings: min 2%, max 10% risk; `max_dd_tol = −0.4 × annual vol`, to react before the damage. Tested on GBM paths with 12% return and 18% vol.
- It cuts risk quickly in a shock, stays low until the equity curve recovers, then re-accelerates. That addresses FOMO and round-trip losses.

**Net exposure:**
- Net exposure is a directional *view*, not a risk measure. Examples: LTCM; the 2007 quants; in 2008 managers cut net from 50% to under 10% while net beta stayed positive.
- Keep **borrow utilisation below 40%** and watch borrow costs.
- Low net offsets dividends received against dividends paid, so high-yield names are under-represented on the short side.
- Lowering net by oversizing a few shorts or by selling futures (lower beta than single stocks) adds concentration and volatility.
- Classification by average net exposure:
  - above +50%: long-only with hedge-fund fees;
  - above +30%: directional;
  - −20% to +20%: serious long/short;
  - −10% to +10%: market neutral (arbitrage or pairs; tail risk).
- Cap net exposure within bands.

**Net beta:**
- Livedoor 2006 anecdote: net was +30%, but the book behaved like beta "1.5 on the way up, 3 on the way down".
- Bull market: long high beta / short low beta gives net about +20% but net beta about +0.5.
- Bear market: long defensives / short the previous leaders gives net +5% to +20% with **net beta −0.1 to −0.5** ("conflicting exposures = balanced").
- Targets: in bull markets, positive net and positive net beta; in bear markets, neutral-to-negative net beta with neutral-to-positive net.

**Concentration:**
- Run **at least as many short names as long** (net-negative concentration) with smaller short bets. The short book otherwise drives portfolio volatility.
- Fidelity study: a **ratio of largest to smallest bet below 2.5** meant lower tracking error and steadier AUM.

**Exchange exposure:** in risk-on markets, long speculative names (Nasdaq, JASDAQ) and short blue chips. The reverse trade is hard (borrow, spreads). In risk-off markets, stay with liquid main-board names.

**Sector exposure:**
- Keep sectors diversified, but don't fully hedge them unless trading intra-sector pairs.
- The best structural shorts are **underperformers within outperforming sectors**.

**Mandate document:**
- objectives and universe;
- strategies and style;
- **statistical profile** (skew and mode);
- exposure targets: gross, net, net beta, concentration, turnover;
- risk: expected vol, drawdown magnitude, duration and frequency.

### Ch9 – Asset Allocation
- **"Smooth" means drawdown depth** (investors' stomach), **duration** (patience) and **frequency** (nerves), not low volatility or high Sharpe. Investors are buying survivability. "Uncorrelated returns" is a mirage, because correlation goes to 1 under stress.
- **Model strategy returns, not prices.** GBM describes markets, not trading; the shape of the return distribution comes from the exit rules.

**Three-regime return generators (daily log returns, n = 5000):**
- MR: wins with p = 2/3 ~ N(0.10%, 0.01%); jumps with p = 0.8% ~ U(−2%, −0.7%); otherwise losses ~ N(−0.15%, 0.02%).
- TF: wins with p = 1/3 ~ N(0.16%, 0.3%); jumps with p = 2/30 ~ Exp(scale 0.4%); otherwise losses ~ N(−0.12%, 0.03%).

**Adversarial shock injectors:**

| Injector | Parameters | Question it answers |
|---|---|---|
| Mean-reversion collapse (replace) | p = 0.25%, U(−1.5%, −0.8%) | how it fails suddenly (by "knockout") |
| Trend-following drawdown regime | starts with p = 0.6%/day, lasts 20 days, N(−0.04%, 0.06%) | how it fails psychologically (a slow bleed, losing "on points") |
| Macro shock on both, same seed (correlated) | p = 0.2%, U(−2%, −1%) | how it fails in a portfolio |
| Crowded/liquidity shock on both | p = 1%, U(−0.75%, −0.4%) | how it fails in a portfolio |

**Classic allocators tested** (rolling 250-day window, weights shifted by 1, gross 200%, $1M; all normalised by Σ|w| so they can go long or short):
- equal weight;
- mean-variance and max-Sharpe: pinv(Σ + 1e−5·I)·μ;
- risk parity: sign(μ)/σ;
- minimum variance: Σ⁻¹·1;
- max diversification: Σ⁻¹·σ;
- HRP: distance √((1−ρ)/2), single linkage, recursive bisection by inverse variance, then sign(μ).

**Results:**
- **Equal weight beat the sophisticated methods. The more sophisticated the allocator, the worse it did under stress.**
- The methods give left-skewed strategies the most weight just before they collapse, because recent volatility is low. They penalise trend-following drawdowns, which are the cost of convexity. Vol targeting cuts *after* the loss.
- "Variance is not risk; ruin is risk." **Survivability comes before optimality.**

**Dynamic Exposure Allocation (DEA), five layers:**
```
L1 upper_band = round( min( min(st_tol/st_dd, lt_tol/lt_dd)·(1 − corr_adj), 1 )·(1 − liq_haircut), 2 )
   st_tol=5%, lt_tol=20%, haircut=10%
   MR: st_dd 6%, lt_dd 18%, corr_adj 0.6  -> 0.30
   TF: st_dd 3.5%, lt_dd 25%, corr_adj −0.2 -> 0.86
L2 elasticity: bands may sum > 1 (1.16 -> max gross 232% at 200% base); only when all strategies perform & equity near ATH
L3 gross_t = risk_appetite(equity[:t], tol ∈ {−8,−12,−18}%, min_risk 0.8, max_risk 2.0, span 20, dd_window 250, 'aggressive')
L4 boost_i = b_i if (other strategy's k=20-day return < 0 and own ≥ 0) else 1;  b_MR = 2.0, b_TF = 1.1
L5 w_i = clip(band_i·boost_i·gross_t, band_i·0.5, band_i·2.0);  r_p = Σ w_i·r_i ;  equity_t = equity_{t−1}(1 + r_p)  (recursive, path-dependent)
```
- **Metrics** (`calc_metrics`, on log returns):
  - CAGR; vol·√252; Sharpe; MaxDD; Calmar = CAGR/|MaxDD|; win rate;
  - **profit ratio = avg_win/avg_loss**;
  - gain expectancy;
  - **tail ratio = p95/|p5|**;
  - **common sense ratio = profit ratio × tail ratio**.
- Average results across scenarios:

| Allocator | Common sense ratio | CAGR | MaxDD | Sharpe |
|---|---|---|---|---|
| DEA | ≈ 6.0 | ≈ 4% | −17% to −20% | about 0.59 |
| Equal weight | 3.1 | | −14% | 0.74 |
| MinVar | 1.5 | | | 0.74 (returns are low) |
| HRP | 0.87 | | | |

- DEA took gold, silver and bronze on CAGR, gain expectancy, profit ratio, tail ratio and common sense ratio.
- Back-of-envelope max drawdown: the formula is an image missing from the text. The book says realised peak-to-trough is usually 2-3× the short-term estimate, and DEA should hold drawdowns to about 23-27% instead of about 30%.
- **The one master parameter is max drawdown tolerance:**
  - −8%: very conservative;
  - −12%: conservative;
  - −18%: growth-oriented;
  - −25%: aggressive.
- Leverage is derived from it. Volatility is a signal, not a target.

### Ch10 – The Trading Journal
**Six costly beliefs:**
- the need to be right;
- the need for action (not trading is a decision);
- the need for validation (attachment to the story);
- loss aversion (the disposition effect, worse during squeezes);
- the need for certainty (perfectionism means arriving after the trade is crowded);
- an external locus of control.
- The journal reinforces an internal locus of control and **Kaizen** (small daily improvements).

**Abraham Wald principle:** the missed trades are the planes that never came back. Log three trade categories:
- **matched**;
- **missed**: a signal with no fill;
- **override**: a fill with no signal.
Then study the motives behind missed trades and overrides, for example skipping shorts after a losing streak, resizing after streaks, or moving stops.

**Part A – nightly reconciliation (Airtable over REST):**
- TradeLog fields: ticker, entry/exit date, strategy, broker, order type, intended vs executed quantity and price, exit price, stop, target, risk %, commission, gross and net P&L, result, missed_trade, broker reference, autoNumber tradeID.
- `_split_trades`: an outer merge of orders and executions on (date, ticker, broker) with `indicator=True`. "both" = matched, "left_only" = missed, "right_only" = override.
- Missed trades and overrides are audit-only: logged, no portfolio change.
- Matched trades go to one of three handlers:
  - `_open_new` when there is no position;
  - `_add_lot` when the trade is in the same direction (cost becomes the weighted average);
  - `_close_fifo` when it is in the opposite direction. This closes the oldest lots first, patches exit price, gross and net P&L and result onto each lot, splits commission pro rata, and handles partial exits. If the closing quantity exceeds the open total, it **reverses**: the surplus opens a new position on the other side.
- Seed existing positions once (idempotent). Keep secrets in `.env` (gitignored). Save a timestamped copy of the portfolio CSV.

**Part B – psychology journal:**
- Two phone forms:
  - morning (about 2 minutes): mindset and confidence on 1-5 scales (aim for 3), checklist done (0/1), performance forecast with two reasons;
  - evening (about 5 minutes): post-session mindset and confidence, actual performance, three things that went well, tomorrow's kaizen, notes, three gratitude entries.
- Computed fields:
  - `bulls_eye = sign(forecast × actual)`: directional calibration only;
  - completeness score out of 120: checklist 20, kaizen 20, notes 10, gratitude 0/6/12/20, other fields 2-5 each;
  - streak: one missed weekday is forgiven, two reset it;
  - multiplier = **1 + streak/20**;
  - final score = score × multiplier.
- Set SMART rewards at 1k, 2k and 3k points.
- AI prompts:
  - weekly: patterns plus bulls_eye checked against the stated reasoning, ignoring P&L;
  - 30-day kaizen themes: are they converting into behaviour?
  - strengths: structural vs conditional;
  - monthly synthesis: no strategy changes;
  - streak-break diagnosis.

**TradeLog analytics (focus on losses):**
- **MAE** = worst daily close against entry over the holding period, as % of entry. Shorts use (max − entry)/entry; longs use (entry − min)/entry.
  - Use it to calibrate stops: if MAE ≪ the stop, tighten; if the loss rate is high, loosen and watch MAE.
  - **MFE/MAE > 1 → trend following; < 1 → mean reversion.** This is the most robust way to reclassify a strategy.
- `drawdown_stats` on cumulative net P&L per trade: max and average depth, max and average duration (in trades), count, frequency.
- `consecutive_losses`: max and average losing run. Use it to stress-test sizing, and **reduce size during losing streaks.**

---

## 3. Components a hedge-fund system should have, per this book

```
[Data] -> [Universe] -> [Relative transform] -> [Regime/Signals] -> [Edge monitor]
   -> [Sizing] -> [Portfolio/Exposure constraints] -> [Risk appetite / DEA] -> [Orders]
   -> [Execution & borrow] -> [Reconciliation/TradeLog] -> [Analytics + Journal] -> feedback
```

1. **Data layer**
   - OHLCV per ticker (prefer a survivorship-free vendor) plus benchmarks (`bm_df`) and FX (`ccy_df`, normalised quote direction).
   - Constituent metadata: sector, sub-industry, exchange, lot size, local currency.
   - Fundamentals and short data: market cap, ADV, short % of float, days-to-cover, borrow utilisation and fee, callable flag, dividend yield and ex-dates, buyback flag, trailing and forward PE, P/B, leverage.
   - Storage: versioned per-symbol time series, ArcticDB style (`write(symbol, df)`, `read(symbol, columns)`, a helper to pull one column across many symbols).
2. **Universe filter**: `eligible_short(ticker, t)` returns True only if:
   - ADV > $1M (configurable);
   - borrow utilisation < 50% (portfolio target < 40%) and not callable/HTB;
   - no active buyback;
   - no ex-dividend date or earnings within N days (or the dividend cost is modelled).
   A crowded-short or squeeze watchlist feeds a separate long-squeeze opportunity list.
3. **Relative transform**: `relative_ohlc(df, bm, fx, rebase|mult)`, used for **every** downstream decision, with absolute series kept alongside. Relative log returns are r_stock − r_bm.
4. **Regime engine**: a pure function `compute_regimes(ohlc) -> DataFrame` covering:
   - breakout(n), turtle(st, lt), SMA/EMA(st, lt);
   - fractal swings per level (avg HLC);
   - higher-highs (shft = 2);
   - floor/ceiling (production level = fractal price).
   It also produces blended `score_abs`, `score_rel`, `score`. Production mode is incremental: recompute on each new bar, diff the last-row snapshot to emit **regime events** (new swing, flip). Multi-timeframe support via a resampler.
5. **Breadth and rotation monitor**:
   - % bull/bear in the universe (absolute vs relative);
   - sector average of `score_rel`;
   - cyclicals-minus-defensives rotation indicator;
   - 36-month monthly beta by sector;
   - beta-momentum ranks.
   These feed the target bands for net beta and net exposure.
6. **Research triage**: last-row snapshot sorted by score plus a returns-table heatmap (1D…Max, position in range) → ranked long and short lists → fundamental-check queue (the 3 buckets: mispricing, rotation, stock-specific).
7. **Edge and strategy-health monitor**, per strategy:
   - rolling (short window) and long-window win rate, average win and loss;
   - arithmetic and geometric expectancy, Kelly;
   - profit ratio, tail ratio, common sense ratio;
   - MFE/MAE to classify each strategy as trend following or mean reversion;
   - for pairs, stationarity re-tests (coint/ADF) that **auto-disable** pairs when they break.
8. **Sizing engine**: `target_shares = round_down(pct · NAV · signal / fraction, lot)`.
   - Modes: fixed %, fixed risk (stop distance), ATR/vol target (annual → daily/√N), inverse beta, rolling-Kelly average (fractional, capped).
   - Rules: trade the difference from the current position; time-stop halving; a 2%-per-trade risk ceiling; size-down during losing streaks.
9. **Portfolio constructor and constraint checker**: compute gross, net, net beta (β-weighted MV/NAV), per-side name count, largest/smallest bet ratio (< 2.5), sector, exchange and currency exposure. Enforce:
   - gross within the band times risk appetite;
   - net within the mandate band (for example −20% to +20%);
   - net-beta target by market regime;
   - at least as many shorts as longs;
   - per-name caps (`size_limit` clip).
10. **Risk-appetite / DEA allocator** (the master control):
    - input: max drawdown tolerance (plus min/max risk, curve shape, drawdown window);
    - output: gross multiplier each day;
    - multi-strategy: upper bands per strategy from failure geometry (short- and long-term drawdowns, correlation penalty, liquidity haircut), elasticity, cross-strategy boost, clip.
    It must be **recursive on realised equity** (no look-ahead).
11. **Stress simulator**: synthetic strategy-return generators (MR/TF), shock injectors (collapse, drawdown regime, correlated macro, crowding) to validate allocators and drawdown tolerances before going live.
12. **Order generation and execution**: an order file of (date, ticker, broker, strategy, quantity, price, stop, target, risk %). Order rules must handle:
    - short-specific constraints: locate/borrow, uptick/SSR, recall handling;
    - lot rounding;
    - local-currency conversion;
    - synthetic stops on relative levels (the exchange can't see them).
    Signals are computed at the close of t and executed at t+1.
13. **Reconciliation and TradeLog**: nightly outer merge of orders and fills into matched/missed/override; FIFO lots with partial exits and reversals; per-lot P&L; append-only audit store.
14. **Analytics and journal**:
    - MAE/MFE per trade;
    - drawdown stats (depth, duration, frequency);
    - consecutive-loss runs;
    - missed and override statistics by motive;
    - trader psychology journal (forms, scoring, streaks);
    - LLM coaching prompts;
    - mandate document generated from the live statistics.

**Key interfaces:**
- `Signal(ticker, t) ∈ [−1, 1]`
- `Sizer(signal, nav, risk_inputs) → shares`
- `Constraints(portfolio) → violations`
- `RiskAppetite(equity_curve) → gross_mult`
- `Allocator(strategy_returns, equity) → weights`
- `Reconcile(orders, fills, portfolio) → (portfolio', audit_records)`

---

## 4. Top 15 principles (ranked)

1. **Survival is the objective.** Size everything off a single **max-drawdown tolerance**. Leverage is derived and gets cut quickly in drawdowns (`risk_appetite`).
2. **Money is made in the money-management module.** Position sizing and exposure control beat stock picking. Express conviction in units of risk, never by feel.
3. **Trade relative, currency-adjusted series** for both books, using the same signals on each side. Short relative underperformers early, not absolute laggards late.
4. **Regime before research.** Only short stocks in bear or sideways relative regimes. Blend several regime methods into one score; no single method is best.
5. **The edge is a number:** positive gain expectancy first, then Sharpe and the rest. Monitor it over long and short windows, and cut exposure when the short-window edge fades.
6. **Know your skew.** Trend following (right skew) is judged by the profit ratio; mean reversion (left skew) by the tail ratio and stationarity. Never lever up left-skewed strategies, and stop them when their assumptions break.
7. **Exits make the P&L.** Plan for profit, loss and time (dead money). Short when a bear-market rally rolls over, not on the breakdown.
8. **Liquidity is the currency of bear markets.** Judge shorts by how easily you can exit; require ADV well above $1M; avoid small caps.
9. **Avoid crowded shorts:** borrow utilisation above 50%, callable or hard-to-borrow, high short % of float. Ride institutional liquidation instead; play squeezes from the long side.
10. **Net exposure is not risk. Manage net beta.** In bear markets aim for neutral-to-negative net beta even when net exposure is positive. Low net does not mean low risk.
11. **Diversify the short book.** At least as many short names as long, smaller short bets, and a largest/smallest bet ratio below about 2.5.
12. **Never average down; never size on conviction; don't equal-weight blindly.** Adjust for volatility or beta (ATR, inverse beta, fractional Kelly), always round down, and keep risk per trade at or below about 2%.
13. **For allocation across strategies, model how they fail, not prices.** Stress-test with injected shocks. Simple or equal weight beats sophisticated optimisers; use failure-geometry bands (DEA).
14. **Avoid look-ahead and survivorship bias.** Signals are generated at t and traded at t+1; P&L uses the prior position. Use survivorship-free data, and accept that biased data makes short backtests conservative.
15. **Debug the programmer.** Reconcile every night; log missed trades and overrides (Wald); track MAE/MFE, drawdown stats and losing streaks; journal your psychology daily with low friction, focusing on process over outcome.
