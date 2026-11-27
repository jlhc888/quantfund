# SPEC-17 — Smart-money disclosure signals

> **Status:** 17a (§17.1, real-data prerequisites) implemented: `data/secmaster_build.py`,
> `data/adapters/openfigi.py`, `CSVUniverseFetcher` (`data.source: csv_universe`), delisting returns in the
> backtest engine, `pit_universe`, the survivorship stamp and its lock refusal, CLI `secmaster-build` and `cusip-map`.
> 17d (§17.5, Congressional trades) implemented: `data/congress.py`, `features/congress.py`, strategy
> `congress_net_buy`, synthetic generator `synth_congress`, CLI `congress-fetch`. 17b, 17c and 17e are specified,
> not built. Extends SPEC-09 §09.7 (Form 4) and §09.8 (13F). Adds 13D/G and Congressional
> trades, a composite, and a screener view on the dashboard (SPEC-16).
>
> **Amendments made in 17a:**
> - **EDGAR has no ticker history.** It gives CIKs, former names, the filing history and TODAY's tickers only. Ticker
>   intervals therefore come from the price vendor's `securities.csv` (plus an optional `ticker_history.csv`), and
>   EDGAR cross-checks today's tickers. A ticker that only EDGAR knows starts after the company's last name change,
>   so earlier history is dropped rather than attached to the wrong company.
> - **Two ticker identifiers.**
>   - `ticker` stays the panel symbol, unique for all time (a vendor's permanent symbol, e.g. `ABC1` for a dead
>     company).
>   - The new `exch_ticker` is the exchange ticker as traded on a date, which can be reused. External data (Form 4,
>     Congress, screeners) joins through `exch_ticker`.
> - **Delisting returns (Shumway 1997).** The vendor's `delist_return` replaces the flat haircut: a dead firm is sold
>   at last close × (1 + delisting return). A delisting is visible in `Panel.as_of` views only after its last bar.
> - **CUSIP → entity.** OpenFIGI returns today's ticker, so a CUSIP resolves to whoever held that exchange ticker on
>   the CUSIP's *last observed* filing date. Its interval is the span it was observed in filings.
> - **`survivorship_safe`** is a class attribute of each fetcher: `csv_universe` True, `csv`/`yfinance` False;
>   synthetic data is generated, not selected, so it counts as safe. `quantfund backtest` stamps unsafe trials.
>   Both `CandidateSet.create` and `Lifecycle.lock` refuse them.

**Motivation:** a "smart money radar" screener (an external static web app the operator reviewed) ranks tickers from
the last 30 days of disclosures:
- insider buying and selling (Form 4);
- position changes in 22 hand-picked hedge funds (13F);
- new activist stakes (13D/G);
- trades by members of Congress (House periodic transaction reports);

all confirmed by price and volume. It shows only today's scores. It has no history, no backtest and no record of
when each filing became public, so nobody can say whether the scores predict anything.

This spec builds the same signals inside quantfund, where each one is timed from the moment it became public and
must pass the research gates before it can carry capital.

**Sources:**
- Seyhun (1986) and Lakonishok & Lee (2001): insider purchases.
- Cohen, Malloy & Pomorski (2012), "Decoding Inside Information": routine vs opportunistic insiders.
- Chen, Hong & Stein (2002): ownership breadth.
- Brav, Jiang, Partnoy & Thomas (2008): hedge-fund activism.
- Ziobrowski et al. (2004, 2011) found a Congressional edge; Eggers & Hainmueller (2013) found none after
  correcting the sample.

## First principles
1. **A disclosure is information only from the moment it is public.** Every row is timed from EDGAR acceptance, or
   from the House Clerk publication date. It is never timed from the trade date, which is up to 2 days early for
   Form 4 and up to 45 days early for 13F and Congress. A screener that keys on trade dates looks good because it
   peeks.
2. **Each source is a separate hypothesis with its own mechanism and lag.** Each is tested alone through G1 before
   any composite. Composite weights are preregistered (equal-weight ranks) or fitted only inside purged CV. Never
   hand-tune them on the full sample. The screener's fixed rules are exactly the untested hand-tuning this
   forbids.
3. **Choosing who counts as "smart" is itself a look-ahead.** A fund list picked today (Berkshire, Pershing,
   Greenlight…) is picked *because* those funds did well. Backtesting that list on the past is survivorship bias.
   The list must be either rule-based as of each date, or frozen with an inclusion date, with earlier history
   marked exploratory.
4. **Buys and sells are not symmetric.** Insiders sell for liquidity, diversification and taxes. Only specific
   sells (non-plan, C-suite, clustered) are tested, and only as a separate preregistered short-side hypothesis.
5. **The edge, if any, lives in small, illiquid names.** Every verdict is reported net of costs under the ADV
   participation cap, with a capacity estimate. A gross-only result is not a result.
6. **What the screen shows must be what was tested.** The dashboard's screener calls the same feature functions as
   the backtest, so there is a single code path.
7. **Real data first.** Verdicts on synthetic data are pipeline checks only. A real verdict needs real prices
   *including delisted names*, because insider buying in small caps is the textbook survivorship trap.

## 17.1 Real-data prerequisites
| item | build | why |
|---|---|---|
| Security master v2 | Ticker ↔ CIK ↔ entity with validity intervals, from EDGAR `company_tickers.json` plus historical submissions (former names and tickers) | Today the security master is synthetic only |
| CUSIP map | CUSIP → entity via OpenFIGI (optional key in `.env` as `QF_OPENFIGI_KEY`). Responses go to the raw archive. Unmapped CUSIPs are counted and reported, never guessed | 13F and 13D/G identify securities by CUSIP |
| Prices with delistings | A CSV/vendor adapter that includes delisted names. `yfinance` is allowed for pipeline runs only, and its verdicts are stamped `survivorship_unsafe=true` | yfinance drops delisted tickers |
| Universe | Liquid-universe rule applied per date from the security master and dollar volume, never today's list | Survivorship |

* **AC-17.1.1** A ticker reused by a different company resolves to different entities either side of the change.
* **AC-17.1.2** A trial run on `yfinance` prices is stamped `survivorship_unsafe` in the ledger. `lock` refuses a
  family whose candidate trials carry the stamp.
* **AC-17.1.3** The delisting-aware fetcher is pure and reproducible from its raw archive. A delisting return of
  −50% costs exactly half the position's last-close value.
* **AC-17.1.4** A CUSIP with a bad check digit never reaches OpenFIGI, and an unmapped CUSIP is reported, never
  guessed.

## 17.2 Form 4 v2: roles, clusters, sells (`data/insiders.py`)
New columns:
- `role` (officer title as filed);
- `is_csuite` (CEO, CFO, COO, President, Chair, or equivalent by regex over the title);
- `is_director`;
- `is_ten_pct`.

New features (`features/fundamental.py`), each over a window W ∈ {30, 90} days of acceptance times:

| feature | definition |
|---|---|
| `cluster_buyers` | distinct owners with code P, acquired, non-plan |
| `csuite_buy` | 1 if any C-suite owner is among them |
| `buy_usd_adv` | Σ purchase $ / 63-day ADV |
| `routine_filter` | drop owners who traded in the same calendar month in each of the previous 3 years (Cohen-Malloy-Pomorski "routine" traders) |
| `cluster_sellers`, `csuite_sell_usd_adv` | code S, non-plan, for the short-side hypothesis only |

10%-owner rows are kept but flagged, because they are often funds rather than managers. Both "with" and "without"
variants are separate trials.

* **AC-17.2.1** Officer titles map to `is_csuite` on a fixture of 30 real titles ("EVP, CFO", "Pres. & CEO",
  "Chief Accounting Officer" → False…).
* **AC-17.2.2** A routine trader's purchases contribute zero when `routine_filter` is on.
* **AC-17.2.3** Plan trades (10b5-1) contribute zero to every feature, buys and sells.

## 17.3 13F changes among tracked funds (`data/holdings13f.py`)
```python
class TrackedFund(BaseModel):
    cik: str; name: str; style: Literal["conviction","activist","macro","quant"]
    tracked_since: date          # the date it was added to the list: history before it is exploratory
```
- `configs/smartmoney/funds.yaml` is the curated list. Each change to it is a new config hash, so it is a new trial.
- **Rule-based alternative:** the top N filers by reported 13F value, ranked as of each quarter's filings.
- **Change classification:** each filer's consecutive known books give NEW / ADD (≥ +10% shares) / TRIM (≤ −10%) /
  EXIT, per (filer, CUSIP, share class). A `13F-HR/A` that restates replaces the book only from its own
  acceptance; one that adds holdings is merged. Both cases follow the SPEC-09 amendment rule.
- **Features:**
  - `fund_consensus_adds` = count of tracked funds with NEW or ADD in their latest known book;
  - `fund_exits`;
  - `fund_new_weight` = the largest new position as a fraction of its book.
- Options rows (put/call) are separate and excluded from these features.

* **AC-17.3.1** A curated fund contributes nothing on dates before `tracked_since` unless the run is flagged
  exploratory, and exploratory trials can never be locked.
* **AC-17.3.2** A position that goes 0 → x is NEW, x → 0 is EXIT, and a 5% change is neither ADD nor TRIM.
* **AC-17.3.3** A restating 13F-HR/A accepted later never changes a change label as of a date before its acceptance.

## 17.4 Activist stakes: Schedule 13D / 13G (`data/activists.py`)
**Mechanism:** a 13D signals an intent to influence the company; reported abnormal returns cluster around the
filing. A 13G is passive and serves as a control.

**Parsing:**
- Structured XML filings (required since December 2024) are parsed fully.
- Older text/HTML filings are parsed on the cover page only (percent of class, CUSIP, filer) and flagged
  `parsed_from_text`.

**Fields:** `kind` (13D | 13G), `amendment`, `filer_cik`, `subject_cik`, `cusip`, `pct`, `acceptance`.

**Features:**
- `new_13d` = an original (non-amendment) 13D with pct ≥ 5, within W days of acceptance;
- `stake_increase` = an amendment that raises pct by ≥ 1 point.

**Timing:** the deadline to file is now 5 business days after crossing 5%. Most of the price move happens at
announcement, so the strategy can only earn post-acceptance drift, and that is all the test measures.

* **AC-17.4.1** An XML fixture and a text fixture of the same filing parse to the same pct and CUSIP.
* **AC-17.4.2** A 13G never sets `new_13d`.
* **AC-17.4.3** The event study measures returns from the first decision close at or after acceptance.

## 17.5 Congressional trades (`data/congress.py`)
**Source:** the House Clerk financial-disclosure index (annual XML) and the electronic PTR documents. Paper-filed
(scanned) PTRs are excluded and counted. The Senate (eFD) is a later, separate source.

**Fields:**
- member, owner (self / spouse / joint / dependent), asset text, `ticker`;
- type (purchase / sale / partial sale / exchange);
- `tx_date`, `notification_date`, `filed_date`;
- `amount_low`, `amount_high`.

**Rules:**
- **Timing:** `available_at` = the first session close *after* `filed_date`. The House publishes a date, not a time,
  so the rule is conservative.
- **Tickers:** resolved through the security master as of `tx_date`. Unresolved assets (funds, bonds, private
  holdings) are dropped. The resolution rate is reported on every run.
- **Amounts:** feature computations use the range midpoint, and a robustness trial uses the range low.
- **Feature:** `congress_net_buyers` = distinct members buying minus distinct members selling within W.

* **AC-17.5.1** A trade filed 44 days after `tx_date` is invisible before the session after its filing date.
* **AC-17.5.2** Paper PTRs never enter the feature, and their count is reported.
* **AC-17.5.3** The ticker resolution rate is printed in the run summary and stored with the trial.

**Amendments made in 17d:**
- **Paper filings are detected by DocID.** Electronic PTRs have DocIDs starting with 2. Paper scans start with 8 or
  9 and have no text layer, so they are listed and counted but never downloaded. An electronic PDF with no
  `Filing ID #` in its text counts as `no_text`.
- **The window starts at disclosure, not at the trade.** Live data showed why: in the first five PTRs fetched
  (November 2026), trades were disclosed a median of 201 days and up to 313 days after the trade, far past the
  45-day legal limit. A window anchored on the trade date would have expired before most trades were public.
- **Options and exchanges are excluded by default** (asset type `ST` only; `exchange` rows dropped). Options are a
  separate trial.
- **Text extraction** uses `pdftotext -layout` (poppler) inside `extract`. The raw bundle stores the index XML and
  each PTR's text with the PDF sha256, so `parse_bundle` re-derives the rows offline.
- **Parsing approach** follows the MIT-licensed day-trader-skill `ptr.py`, rewritten here. The test fixtures are
  two real PTRs and an excerpt of the 2026 index, taken from the House Clerk (public records).
- **Planted-signal check.** On the synthetic panel, `congress_net_buy` recovers the planted signal (IC ≈ 0.03,
  HAC t > 1.5). Re-dating the same rows to the trade date inflates the IC by more than 20%: that is the look-ahead
  a trade-date screener shows.

## 17.6 Price and volume context
Two context features:
- `vol_ratio` = 5-day average volume / 20-day average volume;
- `not_moved` = |return since the first triggering disclosure| < 0.5 × the 21-day sigma.

These are **conditioning variables, not signals**. Each interaction (e.g. cluster buy × not_moved) is a separate
preregistered trial. That makes the screener's "early, price hasn't moved yet" idea testable.

## 17.7 Strategies (`signals/strategies.py`)
| strategy | score | side |
|---|---|---|
| `insider_cluster` | rank(cluster_buyers) + rank(buy_usd_adv), + csuite bonus | long |
| `insider_sell` | rank(cluster_sellers) + rank(csuite_sell_usd_adv) | short only |
| `fund_consensus` | rank(fund_consensus_adds) − rank(fund_exits) | long/short |
| `activist_13d` | new_13d (binary) + stake_increase | long |
| `congress_net_buy` | rank(congress_net_buyers) | long/short |
| `smart_money` | NaN-aware mean of the available component ranks, with equal preregistered weights; a name needs at least one component, and coverage is reported | long/short |

All of them belong to the family `smart_money_v1`, preregistered in `configs/prereg/smart_money.yaml`:
- hypothesis per component;
- W ∈ {30, 90};
- curated vs rule-based fund list;
- decision rules: min net Sharpe, max drawdown and min capacity.

## 17.8 Evaluation protocol
1. **G1** per component vs the random-control baseline, plus naive vs HAC t-statistics and decay tripwires.
2. **Event study** per source: cumulative abnormal return from the first decision close after availability,
   +1…+60 sessions, against the factor model. Event signals are sparse, so this complements the IC.
3. **G2b:** insider buying loads on size, value and short-term reversal, so it must show residual IC and alpha
   after the SPEC-10 factor model. Activists load on size and value.
4. **Costs and capacity:** net of costs under the ADV cap, plus a capacity curve (Sharpe vs AUM).
5. **Selection bias:** every variant is a ledger trial, with effective-K DSR and PBO across the family.
6. **Lock and one-shot holdout.** The holdout must start after the last date the curated fund list was edited.

* **AC-17.8.1** On a synthetic panel with a planted drift after *acceptance*, the event study recovers it. The
  same panel keyed by *trade date* shows the spurious pre-acceptance run-up, proving that the timing rule is
  what removes it.
* **AC-17.8.2** On a panel with no edge, `smart_money` lands at DSR < 0.5 and in the bottom half of the PBO.

## 17.9 Dashboard: Smart money tab (SPEC-16)
- **Screener:** today's names ranked by `smart_money`, with flags in plain words ("cluster buy: 5 insiders, $326K
  open market"), each with the time its filing became public and a link to it.
- **Ticker view:** price chart with insider buys and sells, 13D and Congress markers placed at **availability**
  dates, with trade dates on hover.
- **Evidence status:** each component's latest ledger verdict, so a reader can see which flags are tested and
  which are untested hypotheses.
- Built from the same feature functions as §17.7, with no separate scoring code.

## 17.10 Operations
- `quantfund edgar-fetch --kind 13dg` for activist filings.
- `quantfund congress-fetch --year YYYY` for House PTRs.
- Both use the three-stage fetcher with a raw archive (SPEC-09 §09.4) and the SEC User-Agent from
  `QF_SEC_USER_AGENT`.
- The daily refresh joins the scheduler work (to be specified next).
- **Cross-check (optional):** an external screener's exported JSON may be compared against our parsed counts per
  filing (accession numbers) to catch parser misses (SPEC-09 §09.9). It is never used as evidence, because it has
  no acceptance times.

## Build order
| step | content | depends on | effort |
|---|---|---|---|
| 17a | Security master v2, CUSIP map, delisting-aware price adapter, survivorship stamp | — | M |
| 17b | Form 4 v2 (roles, clusters, routine filter, sells); 13F tracked-fund changes | 17a | M |
| 17c | 13D/G parser and features | 17a | M |
| 17d | Congress PTR ingest and features | 17a | M |
| 17e | Strategies, prereg family, event study, gates; dashboard tab | 17b–d | M |

Exit criterion: each component and the composite has a ledger verdict on real, delisting-aware data, adopt or
graveyard, and the dashboard screener shows that verdict next to every flag.
