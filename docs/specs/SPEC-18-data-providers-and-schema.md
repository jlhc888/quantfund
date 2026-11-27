# SPEC-18 — Data providers (FMP, Equibles) and the operational data schema

> **Status:** implemented (`data/providers/`, `data/schema.py`, CLI `provider-fetch` and `schema`, generated
> `docs/reference/data_schema.md`). The endpoint paths and fields come from each provider's own documentation, read
> on 2026-11-27: Equibles' OpenAPI spec (`api.equibles.com/openapi/v1.json`) and FMP's stable-API pages. Neither
> has been called live yet; the first live fetch is checked against the schema (§18.5), so any field drift fails
> loudly.

**Motivation:** the system runs on synthetic data, CSV exports and free sources (yfinance, EDGAR, the House Clerk).
A paid provider adds three things free sources lack:
- prices that include delisted companies (the survivorship gap of SPEC-17 §17.1);
- one API for prices, corporate actions, fundamentals, insiders, Congress, short interest and 13D/G;
- a second, independent source to cross-check the first (SPEC-09 §09.9).

Two providers are supported, because each covers what the other lacks:

| need | FMP (`financialmodelingprep.com/stable`) | Equibles (`api.equibles.com/v1`) |
|---|---|---|
| auth | header `apikey`; key in `QF_FMP_KEY` | header `Authorization: Bearer eq_…`; key in `QF_EQUIBLES_KEY` |
| daily prices | `historical-price-eod/full` (split-adjusted OHLCV) + `historical-price-eod/dividend-adjusted` (`adjClose`) | `stocks/{t}/prices` (`close`, `adjustedClose`, `listingNotice.delistedOn`) |
| splits / dividends | `splits`, `dividends` | `stocks/{t}/splits` (`priceHistoryAdjusted`), `stocks/{t}/dividends` |
| dead companies | `delisted-companies` (`ipoDate`, `delistedDate`), `symbol-change` | `listingNotice` on every ticker response |
| identifiers | `profile` (`cik`, `cusip`, `isin`, sector, industry, `ipoDate`) | `stocks/{t}` (`cik`, `cusip`, `isin`, `lei`, sector, industry) |
| fundamentals | `income-statement` etc. with **`acceptedDate`** (time) | `financial-facts/{concept}` with `filedDate`, `form`, `documentId` |
| insiders (Form 4) | `insider-trading/search`: no 10b5-1 flag | `stocks/{t}/insider-transactions`: **`isRule10b5One`**, `isOpenMarketTrade` |
| Congress | `house-trades`, `senate-trades` (`disclosureDate`) | `congress/trades` (`filingDate`, `amountFrom/To`) |
| short data | — | `short-interest` (FINRA), `fails-to-deliver` (SEC) |
| 13D/13G | — | `stocks/{t}/beneficial-ownership` (`accessionNumber`, `percentOfClass`, `eventDate`) |
| limits | per plan; max 5000 price rows, 1000 statement rows, 100 delisted rows per request | 100 / 10k / 100k requests a day; `limit` ≤ 500; `meta.hasMore` paging |

## First principles
1. **A provider is a fetcher, not a source of truth for time.** Neither provider records when a value became
   knowable, except FMP's `acceptedDate` and Equibles' filing `acceptedAt`. Knowledge time is created at our
   boundary:
   - a filing with an acceptance time is available at that time (Eastern);
   - a filing with only a date is available at 17:30 ET on that date, so it is first used at the next close
     (`filing_available_at`, SPEC-09 §09.5);
   - FINRA short interest is available 8 sessions after its settlement date;
   - SEC fails-to-deliver are available 30 calendar days after settlement.

   These lags are conservative assumptions, written here so they can be tightened with evidence.
2. **Prices are rebuilt to contract C1.** C1 needs RAW open/high/low/close and an adjusted close. Both providers
   serve split-adjusted bars. Raw bars are rebuilt from the split list (raw = adjusted × product of later split
   ratios; volume divided by it). Whether a series is split-adjusted is **checked per split** from the price jump
   across its effective date, not trusted from a flag (`detect_split_adjusted`).
3. **"Today's" fields are never history.** Sector, industry, CUSIP and "actively trading" in a profile are true
   *now*. They are stored as `profiles` with `fetched_at`, and enter point-in-time reference data only from that
   date forward (`pit_quality = current_only`).
4. **Survivorship is a property of the universe, not the vendor.** An FMP universe built from the active list *plus*
   `delisted-companies` is survivorship-safe, except for dead companies whose ticker was later reused (the provider
   then serves the new company under that symbol). Those are excluded and counted, never merged. A run over
   hand-picked symbols stays `survivorship_unsafe` (SPEC-17 §17.1).
5. **Raw bytes are archived; keys never are.** Every response is stored exactly as served, with the request URL
   *redacted* (no `apikey`, no bearer token). The archive can re-derive every dataset offline (SPEC-09 §09.4).
6. **One schema registry for everything we store.** Every dataset and state file has a declared schema: columns,
   types, key, event-time and knowledge-time columns, producers and consumers (`data/schema.py`). Fetchers
   validate before writing. The generated `docs/reference/data_schema.md` is the documentation of "our database".

## 18.1 Shared HTTP client (`data/providers/http.py`)
`JSONClient(base_url, auth_header, key_env, transport, cache_dir, min_interval, max_retries)`:
- `get(path, params) -> (json, RawRecord)`;
- retries 429 and 5xx with `Retry-After` or exponential back-off;
- raises `ProviderError` on other statuses, with the provider's error message;
- archives `{url_redacted, params_redacted, sha256, fetched_at, body}`.

`paginate()` follows FMP `page` and Equibles `offset` / `meta.hasMore`.

## 18.2 FMP (`data/providers/fmp.py`)
- **Pure parsers** (each takes the decoded JSON):
  - `prices_frame(full, divadj, splits)` → C1 rows;
  - `delisted_frame`, `symbol_changes_frame`, `profile_frame`;
  - `statements_to_facts(rows, statement)` → C5 rows with fields `fund:*` (mapping below), `doc_time = acceptedDate`;
  - `insider_frame(rows)` → `form4` rows (`plan = False`, `plan_known = False`);
  - `congress_frame(rows, chamber)` → `congress` rows.
- **Fetchers:** `FMPPriceFetcher` (`data.source: fmp`) and `fmp_securities()`. The latter builds a vendor
  `securities` table (active + delisted + symbol changes) that feeds `secmaster_build` (SPEC-17 §17.1).
- **Statement field mapping:**

  | FMP field | our field |
  |---|---|
  | `revenue` | `fund:revenue` |
  | `grossProfit` | `fund:gross_profit` |
  | `operatingIncome` | `fund:operating_income` |
  | `netIncome` | `fund:net_income` |
  | `totalAssets` | `fund:assets` |
  | `totalLiabilities` | `fund:liabilities` |
  | `totalStockholdersEquity` | `fund:equity` |
  | `operatingCashFlow` | `fund:cfo` |
  | `weightedAverageShsOut` | `fund:shares_out` |

  `period_end = date`; `period_start` = `period_end` − 3 months for quarters and − 12 months for FY.

## 18.3 Equibles (`data/providers/equibles.py`)
- **Pure parsers:**
  - `prices_frame(prices, splits)` → C1 rows, plus a delisting row from `listingNotice`;
  - `facts_frame(resp, field)` → C5 rows (`doc_id = documentId`, `source_rank` from `form`, `available_at` from
    `filedDate`);
  - `insider_frame(resp, entity)` → `form4` rows (`plan = isRule10b5One`, `plan_known = True`);
  - `congress_frame(resp)` → `congress` rows;
  - `short_interest_frame`, `ftd_frame`, `beneficial_ownership_frame` (13D/G, `doc_id = accessionNumber`),
    `profile_frame`.
- **Fetcher:** `EquiblesPriceFetcher` (`data.source: equibles`).

## 18.4 Operational data schema (`data/schema.py`)
`DatasetSchema(name, kind, contract, description, columns: {name: (dtype, description)}, key, event_time,
knowledge_time, producers, consumers, location)`.

`kind` is one of:
- `store` (versioned Parquet, queryable with DuckDB through `ParquetStore.query`);
- `state` (an atomic JSON or hash-chained journal under `state/<strategy>/`);
- `research` (the ledger and lifecycle under `research/`).

`validate(name, df) -> list[str]` checks columns, dtypes and key uniqueness, and that the knowledge time is tz-aware
UTC. `quantfund schema` prints the registry, and `quantfund schema --validate --store data_store` checks every
stored dataset.

## Acceptance criteria
| id | criterion |
|---|---|
| AC-18.1.1 | the archived request URL and params never contain the API key or bearer token |
| AC-18.1.2 | 429 then 200 is retried; 401 raises `ProviderError` with the provider's message; pagination stops on `hasMore = false` / an empty page |
| AC-18.2.1 | raw prices rebuilt from split-adjusted bars equal the true raw prices across a 4:1 split; volume is scaled inversely; `adj_factor` makes the split neutral in the backtest |
| AC-18.2.2 | `detect_split_adjusted` reports adjusted for a smooth series and raw for one that jumps by the split ratio |
| AC-18.2.3 | an FMP statement row with `acceptedDate` is available at that time (Eastern → UTC); fields map to the canonical names used by the existing fundamentals features |
| AC-18.2.4 | the FMP securities table marks delisted companies, and excludes and counts dead companies whose ticker was reused |
| AC-18.3.1 | Equibles insider rows carry `plan = isRule10b5One` and are available at 17:30 ET of `filedDate` (next close) |
| AC-18.3.2 | Equibles financial facts become C5 rows that `FactTable` accepts; an amended filing (new `documentId`) is a new row |
| AC-18.3.3 | short interest is invisible until 8 sessions after settlement; fails-to-deliver until 30 days after |
| AC-18.4.1 | every frame produced by every provider parser validates against its registered schema |
| AC-18.4.2 | every dataset named in a store write or a state file in the code is registered in the schema (no undocumented data) |
| AC-18.4.3 | the generated `data_schema.md` is current (part of `quantfund docs`) |
