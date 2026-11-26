# SPEC-09 — Point-in-time facts, reference data & vendor adapters

> **Status:** §09.1–§09.5, §09.9 and §09.10 implemented in Phase 3. §09.6–§09.8 implemented in Phase 5
> (`data/fundamentals.py`, `insiders.py`, `holdings13f.py`, `edgar_ingest.py`, `features/fundamental.py`, strategies
> `gross_profitability`, `insider_net_buy`, `ownership_breadth`; CLI `edgar-fetch`). Validated end to end on
> synthetic filings with planted, correctly timed alpha (`data/synthetic_facts.py`). **Real-data verdicts and
> AC-09.6.3 (spot check against filing HTML) are pending: they need `QF_SEC_USER_AGENT` and real prices.**
> **Phase 5 amendments:**
> - **Fact identity includes `period_start`** (C5 `FACT_KEY`): a fiscal Q4 three-month value and the full-year
>   value share a `period_end` and must not supersede each other.
> - **Derived quarters:** Q2-Q4 from year-to-date figures (cash flow is YTD-only in 10-Qs) and Q4 = FY − (Q1+Q2+Q3)
>   when no 9M figure exists; each derived quarter exists only once both inputs are public.
> - **Ownership breadth** is the change in (holders / active filers) over 63 sessions, each filer's latest book known
>   at the decision time; an older quarter filed late never replaces a newer book.
> - **Form 4 amendments** are new rows; for scoring, the first-known copy of (entity, owner, date, shares) counts once.
> - **Synthetic gate results (150 names, dev window, h = 21):** gross profitability ALIVE (IC 0.047, HAC t 5.6) and
>   insider buying ALIVE (IC 0.047, t 6.7) pass G1; ownership breadth INCONCLUSIVE (IC 0.017) fails. With 40 names
>   every planted signal was TRAIN_ONLY: G1 needs cross-sectional breadth.
> - **Look-ahead is measurable:** dating fundamentals at the period end instead of acceptance inflates the same
>   signal's IC (test `test_dating_at_period_end_is_measurable_lookahead`).
> **Amendments made during implementation:**
> - **`doc_time` column (C5).** The primary-source timestamp (EDGAR acceptance) is stored beside `available_at`, so
>   the guard `available_at >= doc_time` can be checked mechanically (`fact_before_doc_time`).
> - **Decision time.** "Known at t" for a daily decision means known by the decision time of date t = session close
>   + 15 min (the same knowledge time as the price bar). A filing accepted at 16:30 ET is first used the next day.
> - **Missing acceptance.** `available_at` = filing date 17:30 ET (the latest acceptance that still gets that filing
>   date), so the first decision close is the next session. This matches AC-09.5.1.
> - **EDGAR acceptance clock.** `acceptanceDateTime` has a "Z" suffix but is US Eastern. It is read as Eastern,
>   the later (conservative) reading if the suffix were right.
> - **Canaries** run on fetched data: `canary_check(panel, canaries, asof)`; configured as `data.canaries`.
> - **Cross-source tolerance** is measured relative to the primary source.
> - **Archetype codes** (§09.10): `available_at_shift` → `zero_lag` (bars) / `fact_before_doc_time` (facts);
>   `restatement_overwrite` → `restatement_overwrite` (diff between stored versions); `unit_error_100x` →
>   `unit_scale`; `stale_repeated_bar` → `repeated_bar` (new ERROR: identical O/H/L/C and volume); `survivorship`
>   → `survivorship`; `ticker_reuse` → `ticker_reuse` (both need the security master).
> - **Synthetic reference data.** The generator now emits a security master, sectors with reclassifications and
>   split-aware shares outstanding from an independent RNG, so existing price paths are byte-identical.

**Extends SPEC-01.** Adds contract **C5 (facts/events)**, a PIT security master, reference/classification data, a three-stage fetcher pattern, an EDGAR client with explicit timing rules, and three new signal sources. All new signals go through gates G1–G4 like any strategy.
**Sources:** Equibles (accession-keyed facts, amendment supersession, raw vs repaired values), OpenBB (fetcher TET pattern; its `_dedup_latest_filed` and Form 4 signature date as counter-examples), fonrex (median consensus, canaries, SEC cross-check), findatapy (per-series "cut"), hedgefundwatcher/hedgefund13ftracker (13F keys, unit heuristic), openbb-workspace-bench & funds_fraud_alert (mutation-certified validators), toraniko (current GICS as a counter-example).

## First principles
1. Every non-price datum is an **event with a knowledge time**, and many are revised. An overwrite turns a revision into look-ahead. So the store is **append-only and keyed by source document**, and every read is `as_of(t)`.
2. Primary sources carry the right timestamps (EDGAR acceptance time); vendors usually drop them. The adapter boundary must **create `available_at` from primary timestamps**, conservatively.
3. Identifiers change. A join through *today's* mapping attaches history to the wrong entity or silently drops dead firms (survivorship). Joins go through a **security master with validity intervals**.
4. Rules catch impossible values; only **redundancy** catches plausible but wrong ones.
5. A validator is code and can be wrong. **Test the testers** by injecting each defect the validator claims to catch.

## 09.1 Contract C5: FactTable (`data/facts.py`)
Long table, append-only, one row per (entity, field, period, dims, document):

| column | type | meaning |
|---|---|---|
| `entity` | str | permanent id from the security master (never a ticker) |
| `field` | str | namespaced: `us-gaap:Revenues`, `form4:shares`, `13f:shares`, `ref:sector` |
| `period_start`, `period_end` | date / NaT | fiscal or event period |
| `value`, `unit`, `dims` | float, str, str | `dims` = `""` or a canonical dimension key |
| `source`, `doc_id` | str | e.g. `sec`, accession number: **part of the unique key** |
| `source_rank` | int | 0 = audited periodic report (10-K/10-Q), 1 = 8-K / press, 2 = vendor |
| `event_time` | datetime UTC | e.g. transaction date |
| `available_at` | datetime UTC | knowledge time (§09.4) |
| `ingested_at`, `parser_version` | datetime, int | lineage |
| `raw_value`, `repaired` | float, bool | a repair never destroys the raw value (Equibles) |

```python
class FactTable:
    def __init__(self, df)                                   # validates columns and the unique key
    def as_of(self, t) -> "FactTable"                        # available_at <= t
    def latest(self, t, by=("entity","field","period_end","dims")) -> pd.DataFrame
        # per key among rows known at t: min source_rank, then max available_at
    def to_wide(self, field, dates, staleness_limit=pd.Timedelta("400D")) -> pd.DataFrame
        # date × entity; cell(t) = latest(t) for the most recent period_end; computed via merge_asof
```
* **AC-09.1.1** Property test: `as_of(t)` never returns a row with `available_at > t`.
* **AC-09.1.2** An original filing (D1, value 100) and a restatement (D2, value 90): `latest(t)` returns 100 for D1 ≤ t < D2 and 90 for t ≥ D2.
* **AC-09.1.3** The same fact in an 8-K (earlier) and a 10-Q (later): `latest` returns the 8-K value until the 10-Q is available, then the 10-Q value.
* **AC-09.1.4** `to_wide` is causal: permuting rows with `available_at > t` leaves row t unchanged.
* **AC-09.1.5** Round-trips through `ParquetStore` with versioned metadata.

## 09.2 Security master (`data/secmaster.py`)
Table `(entity, id_type ∈ {ticker, cik, cusip, isin, figi}, id_value, valid_from, valid_to | None, source)`.
```python
class SecurityMaster:
    def resolve(self, id_type: str, id_value: str, on: date) -> str | None   # no nearest-match fallback
    def ids(self, entity: str, id_type: str, on: date) -> list[str]
```
* **AC-09.2.1** A reused ticker resolves to different entities on either side of its reassignment date.
* **AC-09.2.2** A date outside every validity interval returns None.
* **AC-09.2.3** A validator rejects overlapping intervals for the same `(id_type, id_value)`.

## 09.3 Reference & classification data (`data/reference.py`)
Contract **C1b**: `(entity, field ∈ {sector, industry, subindustry, shares_out, country}, value, valid_from, valid_to, available_at, source, pit_quality ∈ {pit, snapshot, synthetic})`.
- `Panel.as_of(t)` can join `market_cap = close × shares_out` using the record valid at t.
- Snapshot-quality data (e.g. today's GICS applied to history) is labelled honestly.
- Snapshot data blocks G4 promotion for any strategy that neutralises on it, unless the prereg explicitly waives this.

The synthetic generator (SPEC-01 §01.5) gains sectors and style loadings with known values, used by SPEC-10's tests.
* **AC-09.3.1** `as_of(t)` never returns a classification with `available_at > t`.
* **AC-09.3.2** Snapshot-quality data emits a forensics WARN.

## 09.4 Fetcher pattern with raw archive (`data/adapters/`)
```python
class Query(BaseModel, extra="forbid"): symbols: list[str]; start: date; end: date
class RawPayload(BaseModel): content: bytes; fetched_at: datetime; url: str; sha256: str
class Fetcher(Protocol[Q]):
    name: ClassVar[str]; credentials: ClassVar[tuple[str, ...]] = ()
    def transform_query(self, params: dict) -> Q
    def extract(self, q: Q, creds: Mapping[str, SecretStr]) -> RawPayload          # all I/O lives here
    def transform(self, q: Q, raw: RawPayload) -> Panel | FactTable               # PURE
def run(fetcher, params, store: ParquetStore | None, archive_raw: bool = True) -> Panel | FactTable
def conformance(fetcher, fixture: RawPayload, params) -> None                     # shared test helper
```
- Existing adapters become fetchers. `DataAdapter.fetch` stays as a façade.
- Every series carries a **cut** (observation time and timezone, from findatapy). `available_at = cut + publication_lag`.
- **Partial-bar guard:** a bar whose cut is later than now is dropped and logged, never used (Vibe-Trading).
* **AC-09.4.1** `transform` is pure: run twice on a fixture with sockets blocked, it produces identical output.
* **AC-09.4.2** Re-transforming the archived raw payload reproduces the stored dataset exactly, and the raw sha256 is recorded in `meta.json`.
* **AC-09.4.3** Every registered fetcher has a fixture and passes `conformance`.
* **AC-09.4.4** A bar for a session that hasn't closed yet is never present.

## 09.5 EDGAR client and filing timing (`data/adapters/sec.py`, optional extra `sec`)
```python
class EdgarClient:
    def __init__(self, user_agent: str, max_rps: float = 8.0, cache_dir: Path | None = None)
    def submissions(self, cik: str) -> dict; def company_facts(self, cik: str) -> dict
    def filing_index(self, cik: str, accession: str) -> dict
def filing_available_at(acceptance: pd.Timestamp | None, filing_date: date, lag=pd.Timedelta(0)) -> pd.Timestamp
def first_decision_close(available_at: pd.Timestamp) -> pd.Timestamp   # first session close >= available_at
```
**Timing rule (conservative):**
- **Acceptance time known:** `available_at` = acceptance + lag. The fact can first be *decided on* at the first session close at or after `available_at`, and is traded at the next open (contracts C2/C3).
- **Acceptance time unknown:** `available_at` = filing date at 17:30 ET plus one business day.
- **Rate limits:** `max_rps` is honoured. On HTTP 429 the client backs off for the `Retry-After` interval.
- **User agent:** comes from env config, and the client refuses to run if it is unset. Contact details never appear in code.
* **AC-09.5.1** Table-driven timing cases:

  | Acceptance | First decision close |
  |---|---|
  | 08:00 ET | same day |
  | 16:05 ET | next day |
  | Friday 17:45 ET | Monday |
  | missing | filing date + 1 business day |
* **AC-09.5.2** The limiter never exceeds `max_rps` (fake clock).
* **AC-09.5.3** All HTTP in tests is replayed from fixtures.

## 09.6 Fundamentals from XBRL (`data/fundamentals.py`, `features/fundamental.py`)
- `facts_from_companyfacts(raw, cik_to_entity, acceptance)` → FactTable, with `doc_id` = accession and `available_at` from §09.5.
- `standalone_quarters(ft, t, field)` derives Q4 = FY − 9M **inside the `as_of(t)` snapshot**, emitted only when both inputs are known at t.
- `ttm(ft, field, dates)`.
- A small curated concept map; unmapped concepts are logged.
- Per-filing XBRL instances are archived, because the companyfacts API can drop superseded facts.
* **AC-09.6.1** Between an original 10-K and its 10-K/A, `ttm` uses the original.
* **AC-09.6.2** No value is non-NaN before its inputs' first `available_at`.
* **AC-09.6.3** Spot cross-check against filing HTML for 5 fixture companies agrees within 1%.

## 09.7 Insider transactions (Form 4) → strategy `insider_net_buy`
**Mechanism:** open-market purchases are costly signals of private information. Awards, option exercises and tax withholding are compensation mechanics and carry no signal.

**Data:**
- Code `P` only. Exclude `is_10b5_1` trades (pre-scheduled).
- Score = count of distinct buying insiders over 90 days plus dollar purchases / ADV, ranked cross-sectionally.
- `available_at` comes from acceptance, **never** from the signature or transaction date.
- Amendments become new rows, not overwrites.
- A price repair happens only when the reported price / shares falls inside the day's [low, high]; the raw value is kept.
* **AC-09.7.1** Asserts `available_at >= acceptance` on every row.
* **AC-09.7.2** Codes A/M/F contribute zero to the score.
* **AC-09.7.3** The strategy runs through IC triage → purged CV → DSR. Its verdict is recorded in the ledger, adopt or graveyard.

## 09.8 13F holdings → risk input `crowding` and strategy `ownership_breadth`
**Mechanism:** position levels are at least 45 days stale, so this is **not** a copy-trading signal. What persists:
- crowding (overlap across managers, which raises the risk of deleveraging cascades);
- changes in ownership breadth.

**Data:**
- Key `(filer_cik, cusip, put_call, sh_prn)`.
- `available_at` = acceptance, never period end.
- Heuristic: if the median implied price is below $1, the filing is in $ thousands. Fix the units and flag the row.
- The filer universe is taken as of each quarter, to avoid survivorship.
- `crowding_score` feeds SPEC-10 attribution and the risk report.
* **AC-09.8.1** A filing accepted at quarter end + 44 days is invisible before then.
* **AC-09.8.2** Put/call rows are distinct from the share row for the same CUSIP.
* **AC-09.8.3** A $-thousands fixture is detected.

## 09.9 Cross-source consensus, unit checks, canaries (`data/validate.py`, live preflight)
```python
def cross_source_check(primary: Panel, secondary: Panel, fields=("close",), rel_tol=0.005, err_tol=0.02) -> list[Issue]
def unit_scale_check(panel: Panel, ks=(100, 1000)) -> list[Issue]           # ratio to trailing median ≈ k → ERROR
CANARIES: dict[str, dict[str, tuple[float, float]]]                       # symbol -> field -> (lo, hi), reviewed quarterly
def canary_check(fetcher, canaries, asof) -> list[Issue]
```
- Compare **raw** closes on days with no corporate action, because vendors time corporate actions differently.
- Record source lineage, since many free sources resell the same feed.
* **AC-09.9.1** A planted 100× scale error raises a `unit_scale` ERROR.
* **AC-09.9.2** A 2% close mismatch is an ERROR; 0.6% is a WARN.
* **AC-09.9.3** Live preflight aborts on an out-of-range canary.

## 09.10 Mutation-certified validators (`tests/mutation/`)
Each validator and PIT guard declares the defect archetypes it claims to catch:
- one-day `available_at` shift;
- restatement overwrite;
- 100× unit error;
- stale repeated bar;
- survivorship (a dropped delisted name);
- ticker reuse.

The mutation harness plants each archetype into clean synthetic data. The defect must be caught **by the issue code that names it**, and clean data must produce zero issues.
* **AC-09.10.1** Every declared archetype has recall 1.0 on planted cases and 0 false positives on clean data. A new validator cannot merge without its archetypes.
