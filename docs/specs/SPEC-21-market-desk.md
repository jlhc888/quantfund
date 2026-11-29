# SPEC-21 — Market desk, system status, broker accounts and strategy overview

> **Status:** implemented (`data/market.py`, `features/market_mood.py`, `ops/status.py`, `dashboard/` pages Desk,
> Status, Accounts, Overview; CLI `market-snapshot`, `status-check`; `configs/market.yaml`; jobs `market-snapshot`,
> `status-check`).

**Motivation:** the dashboard (SPEC-16, SPEC-19) shows our strategies and accounts, but not the market they trade in,
whether the data providers and brokers are reachable, how each broker account is doing, or every strategy at a
glance. This spec adds four views:
1. **Desk:** the market today: indices and international markets, a fear and greed composite, sector heatmaps,
   breaking news, unusual volume, new unusual options positions, smart-money movement (insiders, 13F, Congress,
   13D/G), Finviz links and screens, and a watchlist.
2. **Status:** every data provider, the news source and every broker: configured, last success, freshness, last
   error.
3. **Accounts:** each broker account and all of them together: NAV, gains, drawdown, Sharpe, returns, and rolling
   portfolio beta over time.
4. **Overview:** every strategy in one table (live, paper, backtest), with the existing strategy page as the detail
   view on click.

## First principles
1. **The dashboard still never fetches.** Network calls happen in jobs (`market-snapshot`, `status-check`) that write
   versioned datasets and status files; every page only reads them (SPEC-16 principle 2). A page with no data says
   which command fills it.
2. **Every number says where it came from and when.** Each panel shows its source and the time of the snapshot it
   reads; stale panels are marked.
3. **Our composite is labelled as ours.** CNN's Fear & Greed Index has no public API. The desk shows a composite
   built the same way from public market data (§21.2), named "Fear & greed (composite)", never presented as CNN's.
4. **No scraping against terms of use.** Finviz has no free API: the desk links each ticker to its Finviz page, and
   fetches Finviz screens only through the Elite export with the operator's own token (`QF_FINVIZ_TOKEN`).
5. **Free sources first, paid when configured.** Prices, news and option chains come from Yahoo Finance through
   `yfinance` (already a project data source). Smart-money panels read the datasets SPEC-17/18 already store.

## 21.1 Market snapshot (`data/market.py`, CLI `market-snapshot`)
`configs/market.yaml` lists what the desk covers:
- `indices` (S&P 500, Nasdaq, Dow, Russell 2000, VIX), `sectors` (the 11 SPDR sector ETFs);
- `international` (major world indices, including Malaysia's FTSE Bursa Malaysia KLCI, `^KLSE`);
- `macro` (TLT, IEF, HYG, RSP, GLD, UUP, BTC-USD);
- `scan` (about 60 large US stocks with their sector, for heatmaps, unusual volume and the 52-week-high count);
- `options` (the symbols whose option chains are scanned), `news` (symbols whose headlines are collected).

The watchlist (§21.6) is added to `scan`, `options` and `news`.

`market-snapshot` writes, each as a new store version with `fetched_at`, `source` and any per-symbol errors in its
metadata:

| dataset | content |
|---|---|
| `market_prices` | two years of daily close and volume for every listed symbol |
| `market_news` | headlines: time, title, publisher, link, related tickers |
| `unusual_volume` | scan symbols whose last volume is ≥ 2.5× their 20-day average, with the day's return |
| `unusual_options` | contracts in the nearest two expiries with volume ≥ 500 and volume ≥ 2× open interest (volume above open interest means new positions); notional = volume × last price × 100 |
| `finviz_screen` | rows of the configured Finviz Elite export, only when `QF_FINVIZ_TOKEN` is set |

A symbol that fails is recorded and skipped; the snapshot never fails as a whole because one ticker did.

## 21.2 Fear and greed composite (`features/market_mood.py`)
Six components, each scored as its percentile in its own trailing 252-session history (0 = most fearful, 100 = most
greedy), averaged:

| component | measure | greed when |
|---|---|---|
| momentum | S&P 500 vs its 125-day average | above |
| strength | net share of scan stocks at 52-week highs minus lows | more highs |
| breadth | equal-weight (RSP) vs cap-weight (SPY) 20-day return | equal weight leads |
| junk bond demand | HYG vs IEF 20-day return | junk leads |
| volatility | VIX vs its 50-day average | VIX below |
| safe haven demand | SPY vs TLT 20-day return | stocks lead |

CNN's seventh component, the put/call ratio, needs data we do not have and is omitted (stated on the panel). Bands:
0–25 extreme fear, 25–45 fear, 45–55 neutral, 55–75 greed, 75–100 extreme greed. The panel shows the score, the
band, every component and a one-year history.

## 21.3 System status (`ops/status.py`, CLI `status-check`)
- **Passive** (always, read-only): for each provider (FMP, Equibles, SEC EDGAR, House Clerk, OpenFIGI, Yahoo
  Finance, Finviz), whether it is configured (its environment variable is set, without ever showing the value), the
  newest successful fetch found in the store's metadata, and freshness.
- **Active** (`status-check`, run by a job): one cheap request per configured provider (a single quote or account
  call), and a `venue-check`-style connection for every broker named in a config. Results go to
  `state/system_status.json` with latency and error text (redacted). Equibles' 100-requests-a-day free tier is
  respected: one request per check.
- The Status page combines both, plus the job runner's last runs (SPEC-19), kill switches and HALT files.

## 21.4 Broker accounts (`dashboard/data.py`)
- One row per account (state folder): broker (`execution.venue.broker`, or paper/shadow), mode, NAV, total gain,
  return, Sharpe, max drawdown, current drawdown, sessions.
- Combined row: the sum of NAVs per session (all USD; SPEC-20 converts at the venue).
- Charts per account and combined: equity, drawdown, and **rolling 63-session beta** to SPY from `market_prices`
  (shown only where both series exist).

## 21.5 Strategy overview (`dashboard/data.py`)
- One row per strategy config, with its stage: **live** (production version on a live venue), **paper** (paper venue
  or a paper broker account with completed runs), or **backtest** (no runs yet).
- Columns: broker, NAV and return (live/paper, from the journal), Sharpe and drawdown (live/paper from the journal;
  backtest from the latest run bundle, SPEC-19), last run, production version.
- Selecting a row opens the existing strategy page (Overview, Calendar, Holdings, Tear sheet, Runs) for that config.

## 21.6 Watchlist (`dashboard/controls.py`)
`state/dashboard/watchlist.jsonl`: a hash-chained journal of symbols with who added or removed them and when, audited like notes.
`market-snapshot` includes watchlist symbols. The desk shows each one's last price, day and month return,
unusual-volume and unusual-options flags, and a Finviz link.

## Schema
New store datasets `market_prices`, `market_news`, `unusual_volume`, `unusual_options`, `finviz_screen`; state files
`system_status.json`, `watchlist.jsonl`, `venue_status.json`. All registered in `data/schema.py`.

## Out of scope
Intraday or streaming data; CNN's own index; paid options-flow feeds (the options panel is built from end-of-day
option chains); scraping any site.

## Acceptance criteria
| id | criterion |
|---|---|
| AC-21.1.1 | `market-snapshot` with an injected downloader writes every dataset in §21.1; a failing symbol is recorded in the metadata and the rest are written |
| AC-21.1.2 | unusual volume flags exactly the symbols whose last volume is ≥ 2.5× the prior 20-day average |
| AC-21.1.3 | unusual options keeps exactly the contracts with volume ≥ 500 and ≥ 2× open interest, sorted by notional |
| AC-21.1.4 | both news formats Yahoo returns (old flat, new `content`) parse to the same columns; duplicates are dropped |
| AC-21.2.1 | each fear and greed component is a 0–100 percentile in its own trailing history; the score is their mean; VIX is inverted |
| AC-21.2.2 | a rising market with falling VIX scores higher than a falling market with rising VIX; bands map as in §21.2 |
| AC-21.3.1 | status rows never contain an environment variable's value; a configured provider with no fetch is "never fetched" |
| AC-21.3.2 | `status-check` with injected probes writes `system_status.json`; a failing probe records its (redacted) error and others still run |
| AC-21.4.1 | account metrics (gain, return, Sharpe, drawdown) equal those computed from the journal's NAVs; rolling beta equals cov/var over 63 sessions |
| AC-21.5.1 | stage is live / paper / backtest per §21.5; a backtest-only strategy takes its Sharpe from its latest run bundle |
| AC-21.6.1 | adding and removing watchlist symbols is audited; a symbol is normalised to upper case and listed once |
| AC-21.7.1 | building every new view writes nothing, and every new page renders with and without data |
