"""The operational data schema: every dataset and state file the system keeps (SPEC-18 §18.4).

"Our database" has three parts:
  * the **store** (``data_store/``): versioned Parquet datasets, one directory per dataset and one ``v=<n>`` per
    write, never overwritten; queryable with SQL through DuckDB (``ParquetStore.query``), each dataset a view;
  * **state** (``state/<strategy>/``, ``state/dashboard/``): atomic JSON snapshots and hash-chained journals that
    the live runner, governance and dashboard append to;
  * **research** (``research/``): the trial ledger with per-trial returns, and the lifecycle journal.
Every store dataset carries an event time (what the row is about) and a knowledge time (``available_at``, UTC:
when we could first have known it). Nothing is read except through ``as_of``-style filters on the knowledge time.

``validate(name, df)`` checks a frame against its schema before it is written. ``docs/reference/data_schema.md``
is generated from this registry by ``quantfund docs``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

DTYPES = {
    "string": "text", "float": "float64", "int": "int64", "bool": "boolean", "date": "date (naive, session day)",
    "ts_utc": "timestamp, tz-aware UTC", "json": "JSON object",
}


@dataclass(frozen=True)
class Col:
    dtype: str
    doc: str
    required: bool = True


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    kind: str  # store | state | research | report
    location: str
    description: str
    columns: dict[str, Col] = field(default_factory=dict)
    key: tuple[str, ...] = ()
    event_time: str | None = None
    knowledge_time: str | None = None
    contract: str = ""
    producers: tuple[str, ...] = ()
    consumers: tuple[str, ...] = ()
    spec: str = ""
    aliases: tuple[str, ...] = ()  # other names the code uses for this dataset or file (patterns allowed)


def _c(**kw) -> dict[str, Col]:
    return {k: (v if isinstance(v, Col) else Col(*v)) for k, v in kw.items()}


AVAIL = ("ts_utc", "knowledge time: when the row could first be known (UTC)")
JOURNAL_COLS = _c(seq=("int", "1, 2, 3 … with no gaps"), ts=("string", "ISO time the event was appended (UTC)"),
                  event=("string", "event name"), payload=("json", "event body"),
                  prev_hash=("string", "hash of the previous event (genesis: 64 zeros)"),
                  hash=("string", "sha256(prev_hash + canonical [seq, ts, event, payload])"))

SCHEMAS: list[DatasetSchema] = [
    # ---------------------------------------------------------------- store: market data
    DatasetSchema(
        "prices", "store", "data_store/prices/v=<n>/data.parquet",
        "Daily bars, one row per (date, symbol). Contract C1: raw OHLC (what traded), adj_close (splits + dividends).",
        _c(date=("date", "session day"), symbol=("string", "panel symbol: unique for all time (secmaster id_type ticker)"),
           open=("float", "raw open"), high=("float", "raw high"), low=("float", "raw low"), close=("float", "raw close"),
           adj_close=("float", "split- and dividend-adjusted close"), volume=("float", "raw shares traded"),
           adj_factor=("float", "adj_close / close; a change in it is a corporate action"), available_at=AVAIL),
        key=("date", "symbol"), event_time="date", knowledge_time="available_at", contract="C1",
        producers=("data.adapters: synthetic, csv, csv_universe, yfinance", "data.providers.fmp", "data.providers.equibles"),
        consumers=("pipeline.load_panel", "backtest.engine", "live.runner"), spec="SPEC-01, SPEC-09 §09.4, SPEC-18"),
    DatasetSchema(
        "secmaster", "store", "data_store/secmaster/v=<n>/data.parquet",
        "Point-in-time security master: which entity held which identifier when. No two entities hold one identifier "
        "at the same time.",
        _c(entity=("string", "permanent entity id: CIK0000320193 or V:<vendor symbol>"),
           id_type=("string", "ticker | exch_ticker | cik | cusip | isin | figi"), id_value=("string", "identifier"),
           valid_from=("date", "first day the mapping holds"), valid_to=Col("date", "exclusive end; empty while live", False),
           source=("string", "vendor | edgar | edgar_current | openfigi+observed | synthetic")),
        key=("id_type", "id_value", "valid_from"), event_time="valid_from", contract="secmaster",
        producers=("data.secmaster_build", "cli secmaster-build", "data.synthetic"),
        consumers=("Panel.secmaster", "features.to_symbols", "risk.factor_model", "universe.pit_universe"),
        spec="SPEC-09 §09.2, SPEC-17 §17.1"),
    DatasetSchema(
        "reference", "store", "data_store/reference/v=<n>/data.parquet",
        "Point-in-time reference data (contract C1b): sector, industry, shares outstanding per entity.",
        _c(entity=("string", "entity id"), field=("string", "sector | industry | subindustry | shares_out | country"),
           value=("string", "value (numeric fields stored as text, parsed on read)"), valid_from=("date", "start"),
           valid_to=Col("date", "exclusive end", False), available_at=AVAIL, source=("string", "vendor"),
           pit_quality=("string", "pit | current_only | synthetic: how trustworthy the history is")),
        key=("entity", "field", "valid_from", "available_at"), event_time="valid_from", knowledge_time="available_at",
        contract="C1b", producers=("data.synthetic", "provider profiles (current_only)"),
        consumers=("risk.factor_model", "dashboard sector exposure"), spec="SPEC-09 §09.3"),
    DatasetSchema(
        "profiles", "store", "data_store/profiles/v=<n>/data.parquet",
        "Company profiles as a provider shows them TODAY. Never history: usable only from fetched_at forward.",
        _c(symbol=("string", "ticker"), companyName=("string", "name"), cik=Col("string", "SEC CIK", False),
           cusip=Col("string", "CUSIP", False), isin=Col("string", "ISIN", False), exchange=("string", "exchange"),
           sector=Col("string", "sector today", False), industry=Col("string", "industry today", False),
           provider=("string", "fmp | equibles"), fetched_at=("ts_utc", "when this snapshot was taken")),
        key=("provider", "symbol", "fetched_at"), event_time="fetched_at", knowledge_time="fetched_at",
        producers=("data.providers.fmp.profile_frame", "data.providers.equibles.profile_frame"),
        consumers=("secmaster_build (cross-check)", "reference (current_only)"), spec="SPEC-18 principle 3"),
    DatasetSchema(
        "securities", "store", "data_store/securities/v=<n>/data.parquet (and <vendor dir>/securities.csv)",
        "Vendor universe: every security that traded, dead ones included. The input to secmaster-build and to the "
        "csv_universe fetcher.",
        _c(symbol=("string", "permanent vendor symbol"), exch_ticker=("string", "exchange ticker"),
           cik=Col("string", "CIK", False), name=Col("string", "company name", False), first_date=("date", "first bar"),
           last_date=Col("date", "last bar; empty while listed", False),
           delist_reason=Col("string", "why it stopped trading", False),
           delist_return=Col("float", "return from last close to delisting value", False)),
        key=("symbol",), event_time="first_date", contract="securities",
        producers=("data.providers.fmp.securities_frame", "vendor export"),
        consumers=("data.secmaster_build", "adapters.CSVUniverseFetcher"), spec="SPEC-17 §17.1, SPEC-18 §18.2"),
    DatasetSchema(
        "cusip_map", "store", "data_store/cusip_map/v=<n>/data.parquet",
        "CUSIP → FIGI and today's ticker from OpenFIGI. Resolved to entities point-in-time by cusip_rows.",
        _c(cusip=("string", "9-character CUSIP (check digit verified)"), figi=("string", "FIGI"),
           composite_figi=Col("string", "composite FIGI", False), ticker=("string", "today's ticker"),
           name=Col("string", "name", False), exch_code=Col("string", "exchange code", False),
           security_type=Col("string", "e.g. Common Stock", False), market_sector=Col("string", "e.g. Equity", False)),
        key=("cusip",), producers=("data.adapters.openfigi", "cli cusip-map"), consumers=("openfigi.cusip_rows",),
        spec="SPEC-17 §17.1"),
    DatasetSchema(
        "cusip_unmapped", "store", "data_store/cusip_unmapped/v=<n>/data.parquet",
        "CUSIPs OpenFIGI could not map, with the reason. Reported, never guessed.",
        _c(cusip=("string", "CUSIP"), reason=("string", "bad_check_digit | not_found | provider error")),
        key=("cusip",), producers=("cli cusip-map",), spec="SPEC-17 §17.1"),
    # ---------------------------------------------------------------- store: filings and disclosures
    DatasetSchema(
        "fundamentals", "store", "data_store/fundamentals/v=<n>/data.parquet",
        "Bitemporal financial facts (contract C5). An original filing and its restatement are separate rows.",
        _c(entity=("string", "entity id"), field=("string", "fund:revenue | fund:gross_profit | fund:assets | …"),
           period_start=Col("date", "start of the period; empty for instants (balance sheet)", False),
           period_end=("date", "end of the period"), value=("float", "reported value"), unit=("string", "USD, shares …"),
           dims=("string", "XBRL dimensions key; empty for the consolidated figure"),
           source=("string", "sec | fmp | equibles"), doc_id=("string", "accession number or provider document id"),
           source_rank=("int", "0 audited (10-K/10-Q), 1 press release (8-K), 2 other"),
           event_time=Col("ts_utc", "period end as a time", False),
           available_at=AVAIL, doc_time=Col("ts_utc", "acceptance time when known", False),
           ingested_at=Col("ts_utc", "when we stored it", False), parser_version=("int", "parser version"),
           raw_value=Col("float", "value before any repair", False), repaired=Col("bool", "value was repaired", False)),
        key=("entity", "field", "period_start", "period_end", "dims", "doc_id"), event_time="period_end",
        knowledge_time="available_at", contract="C5",
        producers=("data.fundamentals (EDGAR XBRL)", "data.providers.fmp.statements_to_facts",
                   "data.providers.equibles.facts_frame"),
        consumers=("features.fundamental", "signals gross_profitability"), spec="SPEC-09 §09.1, §09.6, SPEC-18"),
    DatasetSchema(
        "form4", "store", "data_store/form4/v=<n>/data.parquet",
        "Insider transactions (Form 4), one row per transaction.",
        _c(entity=("string", "issuer entity"), owner=("string", "insider (CIK or name)"),
           code=("string", "transaction code: P purchase, S sale, A award, M exercise, F tax, G gift …"),
           acquired=("bool", "shares acquired (A) rather than disposed (D)"), shares=("float", "shares"),
           price=("float", "price per share (repaired if needed)"), raw_price=("float", "price as filed"),
           repaired=("bool", "price was repaired"), value=("float", "shares × price"), date=("date", "transaction date"),
           plan=("bool", "under a Rule 10b5-1 plan"), doc_id=("string", "accession or provider id"),
           doc_time=Col("ts_utc", "acceptance time when known", False), available_at=AVAIL,
           plan_known=Col("bool", "False when the source has no 10b5-1 flag (FMP)", False)),
        key=("doc_id", "entity", "owner", "date", "code", "shares"), event_time="date", knowledge_time="available_at",
        producers=("data.insiders (EDGAR)", "data.providers.fmp.insider_frame", "data.providers.equibles.insider_frame"),
        consumers=("features.fundamental.insider_features", "signals insider_net_buy"), spec="SPEC-09 §09.7"),
    DatasetSchema(
        "holdings13f", "store", "data_store/holdings13f/v=<n>/data.parquet",
        "13F holdings: one row per (filer, CUSIP, put/call, share type) per filing.",
        _c(filer=("string", "filer CIK"), cusip=("string", "CUSIP"), put_call=("string", "'', PUT or CALL"),
           sh_prn=("string", "SH shares or PRN principal"), shares=("float", "shares"), value=("float", "USD"),
           units_fixed=("bool", "values were in $ thousands and were scaled"), period_end=("date", "quarter end"),
           doc_id=("string", "accession"), available_at=AVAIL),
        key=("filer", "cusip", "put_call", "sh_prn", "doc_id"), event_time="period_end", knowledge_time="available_at",
        producers=("data.holdings13f (EDGAR)",), consumers=("features.fundamental.ownership_features",),
        spec="SPEC-09 §09.8"),
    DatasetSchema(
        "congress", "store", "data_store/congress/v=<n>/data.parquet",
        "Stock trades disclosed by members of Congress, one row per transaction.",
        _c(doc_id=("string", "PTR DocID or provider id"), row=("int", "row within the document"),
           member=("string", "Last, First"), district=("string", "state + district, or position"),
           owner=("string", "self | spouse | joint | dependent"), asset=("string", "asset description"),
           exch_ticker=Col("string", "ticker as written in the filing", False),
           asset_type=Col("string", "ST stock, OP option, OT other …", False),
           type=("string", "purchase | sale | partial_sale | exchange"), tx_date=("date", "trade date"),
           notification_date=Col("date", "date the member was notified", False), filed_date=("date", "filing date"),
           amount_low=("float", "low end of the disclosed range"), amount_high=("float", "high end"),
           description=Col("string", "notes", False), available_at=AVAIL),
        key=("doc_id", "row"), event_time="tx_date", knowledge_time="available_at",
        producers=("data.congress (House Clerk)", "data.providers.fmp.congress_frame",
                   "data.providers.equibles.congress_frame"),
        consumers=("features.congress", "signals congress_net_buy"), spec="SPEC-17 §17.5", aliases=("congress_raw_*",)),
    DatasetSchema(
        "beneficial_ownership", "store", "data_store/beneficial_ownership/v=<n>/data.parquet",
        "Schedule 13D (activist) and 13G (passive) stakes above 5%, one row per filing.",
        _c(entity=("string", "issuer entity"), doc_id=("string", "accession number"), filer_cik=("string", "filer CIK"),
           filer_name=("string", "filer"), kind=("string", "13D | 13G"), amendment=("bool", "is an amendment"),
           event_date=Col("date", "date the threshold was crossed", False), filed_date=("date", "filing date"),
           shares=Col("float", "shares", False), pct=Col("float", "percent of class", False),
           source=("string", "equibles | sec"), available_at=AVAIL),
        key=("doc_id", "entity"), event_time="event_date", knowledge_time="available_at",
        producers=("data.providers.equibles.beneficial_ownership_frame",), consumers=("SPEC-17 §17.4 (17c)",),
        spec="SPEC-17 §17.4, SPEC-18"),
    DatasetSchema(
        "short_interest", "store", "data_store/short_interest/v=<n>/data.parquet",
        "FINRA short interest, twice a month per stock.",
        _c(entity=("string", "entity"), settlement_date=("date", "settlement date"),
           short_position=("float", "shares short"), change=Col("float", "change since last report", False),
           avg_daily_volume=Col("float", "average daily volume", False),
           days_to_cover=Col("float", "short position / ADV", False), source=("string", "equibles"), available_at=AVAIL),
        key=("entity", "settlement_date", "source"), event_time="settlement_date", knowledge_time="available_at",
        producers=("data.providers.equibles.short_interest_frame",), spec="SPEC-18 principle 1 (8-session lag)"),
    DatasetSchema(
        "fails_to_deliver", "store", "data_store/fails_to_deliver/v=<n>/data.parquet",
        "SEC fails-to-deliver by settlement date.",
        _c(entity=("string", "entity"), settlement_date=("date", "settlement date"), quantity=("float", "shares failed"),
           price=Col("float", "price", False), source=("string", "equibles"), available_at=AVAIL),
        key=("entity", "settlement_date", "source"), event_time="settlement_date", knowledge_time="available_at",
        producers=("data.providers.equibles.ftd_frame",), spec="SPEC-18 principle 1 (30-day lag)"),
    # ---------------------------------------------------------------- state (per strategy, state/<strategy>/)
    DatasetSchema(
        "journal.jsonl", "state", "state/<strategy>/journal.jsonl",
        "The source of truth of the live runner: a hash-chained, append-only event log. Events: run_started, "
        "preflight_completed, decision_computed, order_intent, order_submitted, order_rejected, order_abandoned, "
        "order_unknown, order_cancel_requested, order_closed, fill, recon_break, rule_breach, contract_violation, "
        "run_halted, run_completed.",
        JOURNAL_COLS, key=("seq",), event_time="ts", contract="C6", producers=("live.runner",),
        consumers=("live.brief", "dashboard.data", "execution.tca", "live.governance.promotion_report"), spec="SPEC-08 §08.1"),
    DatasetSchema("book.json", "state", "state/<strategy>/book.json",
                  "Atomic snapshot of positions confirmed at the last run_completed (with a generation counter).",
                  _c(positions=("json", "symbol → shares"), generation=("int", "write counter")),
                  producers=("live.runner",), consumers=("live.runner.reconcile_state", "live.brief"), spec="SPEC-08 §08.1"),
    DatasetSchema("decisions.jsonl", "state", "state/<strategy>/decisions.jsonl",
                  "Human-readable derived view: one line per run with status, NAV, targets and orders.",
                  _c(as_of=("string", "session"), status=("string", "traded | hold | halted_… | dry_run"),
                     nav=("float", "NAV"), n_orders=("int", "orders"), config_hash=("string", "config")),
                  producers=("live.runner",), consumers=("cli status", "dashboard accounts"), spec="SPEC-06"),
    DatasetSchema("paper_broker.json", "state", "state/<strategy>/paper_broker.json",
                  "The paper venue's own state (cash, positions, fills, orders): the broker side of reconciliation.",
                  _c(cash=("float", "cash"), positions=("json", "symbol → shares"), fills=("json", "fills"),
                     orders=("json", "client order id → order")),
                  producers=("execution.broker.PaperBroker",), spec="SPEC-08"),
    DatasetSchema("killswitch.json", "state", "state/<strategy>/killswitch.json (+ killswitch.audit.jsonl)",
                  "Latched kill switch: survives restarts until an operator resets it; every trip and reset audited.",
                  _c(level=("int", "0 CLEAR … 4 SHUTDOWN"), reason=("string", "why"), since=("string", "when"),
                     by=Col("string", "who or what tripped it", False)),
                  producers=("risk.killswitch", "dashboard.controls", "cli kill"), consumers=("live.runner", "live.brief"),
                  spec="SPEC-05 §05.8", aliases=("killswitch.audit.jsonl",)),
    DatasetSchema("approvals.jsonl", "state", "state/<strategy>/approvals.jsonl",
                  "Hash-chained approvals: approval_granted (stage, config hash, expiry, report sha256) and "
                  "approval_revoked.", JOURNAL_COLS, key=("seq",), producers=("live.governance", "cli approve"),
                  consumers=("live.runner preflight", "live.brief"), spec="SPEC-08 §08.4"),
    DatasetSchema("control_audit.jsonl", "state", "state/<strategy>/control_audit.jsonl",
                  "Every control-panel attempt: control_attempt, then control_done / control_refused / control_failed.",
                  JOURNAL_COLS, key=("seq",), producers=("dashboard.controls",), consumers=("dashboard audit trail",),
                  spec="SPEC-16 §16.2"),
    DatasetSchema("HALT", "state", "state/<strategy>/HALT",
                  "Out-of-band stop sentinel: while the file exists no run starts. Its text says who and why.",
                  {}, producers=("operator", "dashboard.controls"), consumers=("live.runner",), spec="SPEC-08"),
    DatasetSchema("notes.jsonl", "state", "state/dashboard/notes.jsonl",
                  "Notes library: note_created / note_updated / note_closed / note_reopened.", JOURNAL_COLS,
                  key=("seq",), producers=("dashboard.controls.Notes",), consumers=("dashboard notes, calendar",),
                  spec="SPEC-16"),
    DatasetSchema("preferences.json", "state", "state/dashboard/preferences.json",
                  "Brief-topic cadences (daily / weekly / off per area). Never hides ACT or WATCH.",
                  _c(topics=("json", "area → cadence"), updated_by=("string", "operator"), updated_at=("string", "when")),
                  producers=("dashboard.controls.Preferences",), spec="SPEC-16"),
    DatasetSchema("market_prices", "store", "data_store/market_prices/v=<n>/",
                  "Market desk prices (SPEC-21): two years of daily close and volume for indices, sector ETFs, "
                  "world indices, macro proxies, the scan universe and the watchlist. Not point-in-time research "
                  "data: a display snapshot from Yahoo Finance.",
                  _c(date=("date", "session"), symbol=("string", "Yahoo ticker"), close=("float", "close"),
                     volume=("float", "volume")), key=("date", "symbol"), event_time="date",
                  producers=("data.market", "cli market-snapshot"), consumers=("dashboard desk", "features.market_mood"),
                  spec="SPEC-21 §21.1"),
    DatasetSchema("market_news", "store", "data_store/market_news/v=<n>/",
                  "Headlines for the desk; one row per story, with the feeds that carried it.",
                  _c(id=("string", "story id"), time=("ts_utc", "published"), title=("string", "headline"),
                     publisher=("string", "publisher"), link=("string", "URL"), tickers=("string", "feeds")),
                  key=("id",), producers=("data.market",), consumers=("dashboard desk",), spec="SPEC-21 §21.1"),
    DatasetSchema("unusual_volume", "store", "data_store/unusual_volume/v=<n>/",
                  "Scan symbols whose last volume is at least 2.5 times their prior 20-day average.",
                  _c(symbol=("string", "ticker"), date=("date", "session"), volume=("float", "last volume"),
                     avg_volume=("float", "20-day average"), ratio=("float", "volume / average"),
                     sector=("string", "sector"), **{"return": ("float", "day return")}),
                  key=("symbol",), producers=("data.market",), consumers=("dashboard desk",), spec="SPEC-21 §21.1"),
    DatasetSchema("unusual_options", "store", "data_store/unusual_options/v=<n>/",
                  "Option contracts (nearest two expiries) with volume of at least 500 and at least twice open "
                  "interest, by notional: positions opened that day.",
                  _c(symbol=("string", "underlying"), contract=("string", "contract symbol"),
                     type=("string", "call | put"), expiry=("string", "expiry"), strike=("float", "strike"),
                     last=("float", "last price"), volume=("float", "volume"), open_interest=("float", "open interest"),
                     vol_oi=("float", "volume / open interest"), notional=("float", "volume × last × 100"),
                     iv=("float", "implied volatility"), as_of=("string", "snapshot day")),
                  key=("contract",), producers=("data.market",), consumers=("dashboard desk",), spec="SPEC-21 §21.1"),
    DatasetSchema("finviz_screen", "store", "data_store/finviz_screen/v=<n>/",
                  "Rows of the configured Finviz Elite export screens (only with QF_FINVIZ_TOKEN); columns as Finviz "
                  "exports them, plus the screen name.",
                  _c(screen=("string", "screen name from configs/market.yaml")), producers=("data.market",),
                  consumers=("dashboard desk",), spec="SPEC-21 §21.1"),
    DatasetSchema("system_status.json", "state", "state/system_status.json",
                  "The last active status check: one result per provider and broker, with latency and a redacted "
                  "error.", _c(checked_at=("string", "UTC ISO time"), results=("json", "name, ok, latency_ms, detail")),
                  producers=("ops.status", "cli status-check"), consumers=("dashboard status",), spec="SPEC-21 §21.3"),
    DatasetSchema("venue_status.json", "state", "state/<strategy>/venue_status.json",
                  "The last broker connection check for an account.",
                  _c(checked_at=("string", "UTC ISO time"), ok=("bool", "connected and identity checks passed"),
                     detail=("string", "redacted detail")),
                  producers=("cli venue-check", "ops.status"), consumers=("dashboard status",), spec="SPEC-21 §21.3"),
    DatasetSchema("watchlist.jsonl", "state", "state/dashboard/watchlist.jsonl",
                  "Watchlist on a hash-chained journal: watch_added / watch_removed, each with who did it.",
                  JOURNAL_COLS, key=("seq",), producers=("dashboard.controls.Watchlist",),
                  consumers=("dashboard desk", "cli market-snapshot"), spec="SPEC-21 §21.6"),
    DatasetSchema("venue_instruments.json", "state", "state/<strategy>/venue_instruments.json",
                  "Our symbols mapped to each broker's instrument ids (IB conId, Alpaca asset_id, moomoo code), "
                  "qualified once: exactly one US stock or ETF in USD with multiplier 1. Positions are keyed by these "
                  "ids; an unmapped position is a reconciliation break.",
                  _c(venue=("string", "ib | alpaca | moomoo"), symbol=("string", "panel symbol"),
                     venue_id=("string", "venue instrument id"), sec_type=("string", "STK | ETF"),
                     currency=("string", "USD"), multiplier=("float", "1"), min_tick=("float", "price increment"),
                     shortable=("bool", "borrow available; unknown = shorts refused"),
                     code=("string", "what the venue's order call takes")),
                  key=("venue", "symbol"), producers=("execution.venues.base.VenueMap", "cli venue-qualify"),
                  consumers=("execution.venues.base.VenueAdapter",), spec="SPEC-20 §20.1"),
    DatasetSchema("production.jsonl", "state", "state/<strategy>/production.jsonl",
                  "The production pointer: one `version` event per promote or rollback, naming the run bundle and "
                  "config hash the daily run may trade. Append-only; `previous` makes rollback an undo stack.",
                  JOURNAL_COLS, key=("seq",), producers=("live.production", "cli production-promote",
                                                         "cli production-rollback"),
                  consumers=("live.runner preflight", "cli production-show", "ops.housekeeping"), spec="SPEC-19 §19.5"),
    DatasetSchema("runs.jsonl", "state", "state/jobs/runs.jsonl (+ state/jobs/<job_run_id>/<step>.log)",
                  "One job_run event per scheduled-job run: status, reason, and per step its status, attempts, exit "
                  "code and duration. Step logs are redacted of every credential in the environment.",
                  JOURNAL_COLS, key=("seq",), producers=("ops.jobs", "cli job-run", "cli job-tick"),
                  consumers=("cli job-status", "ops.housekeeping"), spec="SPEC-19 §19.3"),
    DatasetSchema("notifications.jsonl", "state", "state/notifications.jsonl",
                  "Every alert sent by the shared notifier (job runs, daily runs), after redaction. The log channel "
                  "is always on, so an alert that failed to reach a phone is still on disk.",
                  _c(ts=("string", "UTC ISO time"), level=("string", "info | error"), title=("string", "title"),
                     message=("string", "redacted message")),
                  producers=("core.notify",), consumers=("operator",), spec="SPEC-19 §19.4"),
    # ---------------------------------------------------------------- research
    DatasetSchema("ledger.jsonl", "research", "research/ledger.jsonl (+ research/ledger_returns/<trial_id>.parquet)",
                  "Every backtest is a trial: family, hypothesis, config + hash, metrics, evidence kind, eval window, "
                  "prereg hash, exploratory and survivorship stamps. Daily returns per trial in Parquet.",
                  JOURNAL_COLS, key=("seq",), producers=("research.ledger", "cli backtest", "cli holdout"),
                  consumers=("research.selection", "research.lifecycle", "dashboard research"), spec="SPEC-03 §03.4, SPEC-11"),
    DatasetSchema("lifecycle.jsonl", "research", "research/lifecycle/lifecycle.jsonl",
                  "Research lifecycle per family: locked, holdout_started, holdout_completed. One lock and one holdout "
                  "per family, ever.", JOURNAL_COLS, key=("seq",), producers=("research.lifecycle",),
                  consumers=("live.governance", "live.brief", "dashboard research"), spec="SPEC-11 §11.6"),
    DatasetSchema("manifest.json", "research", "research/artifacts/<kind>/<name>/<hash>/manifest.json",
                  "Artifact lineage: what data, code and parameters produced a feature, label or model. (A run "
                  "bundle's manifest.json is described under `run bundle`.)",
                  _c(spec=("json", "artifact spec"), hash=("string", "content hash")), producers=("research.lineage",),
                  spec="SPEC-11", aliases=("*.latest.json",)),
    DatasetSchema("run bundle", "research", "runs/<run_id>/ (manifest.json, metrics.json, returns.parquet, "
                  "weights.parquet, trades.parquet, rankings_latest.csv, weights_latest.csv, contributions.csv, "
                  "factor.parquet, factor_summary.json, tear sheets)",
                  "One immutable folder per backtest, written atomically before its ledger trial is recorded. The "
                  "manifest names everything that produced the result; the rest is enough to re-render every tear "
                  "sheet. returns.parquet columns: portfolio, gross, benchmark, turnover, costs, equity (by date).",
                  _c(run_id=("string", "<UTC yyyymmddThhmmss>-<spec hash[:8]>"),
                     spec_hash=("string", "hash of config hash, data hash and code revision"),
                     trial_id=("string", "ledger trial"), family=("string", "research family"),
                     evidence=("string", "dev_backtest | full_sample"), eval_window=("json", "[start, end]"),
                     config=("json", "full config"), config_hash=("string", "config hash"),
                     data_hash=("string", "close-price panel hash"), data_source=("string", "data.source"),
                     survivorship_unsafe=("bool", "data drops delisted companies"),
                     code_rev=("string", "git revision"), code_dirty=("bool", "uncommitted changes"),
                     n_trials=("float", "raw K used for the deflated Sharpe"),
                     created_at=("string", "UTC ISO time")),
                  key=("run_id",), producers=("research.runs", "cli backtest"),
                  consumers=("research.tearsheet_html", "cli runs-list", "cli runs-show", "cli runs-compare"),
                  spec="SPEC-19 §19.1", aliases=("metrics.json", "factor_summary.json")),
    DatasetSchema("index.jsonl", "research", "runs/index.jsonl",
                  "One line per run bundle, appended after the bundle is in place: the list behind `runs-list`.",
                  _c(run_id=("string", "bundle"), strategy=("string", "strategy"), family=("string", "family"),
                     trial_id=("string", "ledger trial"), evidence=("string", "evidence kind"),
                     created_at=("string", "UTC ISO time"), cagr=("float", "net CAGR"), sharpe=("float", "net Sharpe"),
                     sortino=("float", "net Sortino"), max_drawdown=("float", "net max drawdown"),
                     calmar=("float", "net Calmar"), annual_turnover=("float", "turnover per year")),
                  key=("run_id",), producers=("research.runs",), consumers=("cli runs-list",), spec="SPEC-19 §19.1"),
    DatasetSchema("prompt cache", "research", "<agents cache path>.jsonl",
                  "Agent prompt records (prompt_record events): the audit record of every LLM call.", JOURNAL_COLS,
                  key=("seq",), producers=("agents.cache",), spec="SPEC-13 §13.2"),
    DatasetSchema("qualification.json", "report", "reports/qualification.json",
                  "Paper-qualification report: checks, pass/fail and sha256 (referenced by a LIVE approval).",
                  _c(passed=("bool", "all checks passed"), checks=("json", "list of checks"), sha256=("string", "hash")),
                  producers=("live.qualify", "cli qualify"), consumers=("cli approve", "live.brief"), spec="SPEC-08 §08.10"),
]
INTERNAL_FILES = {"meta.json", "raw.json", "raw.bin", "index.json"}  # store / archive internals, not datasets
BY_NAME = {s.name: s for s in SCHEMAS}


def get(name: str) -> DatasetSchema:
    return BY_NAME[name]


def registered(name: str) -> bool:
    """True if ``name`` is a registered dataset or file, or matches an alias pattern."""
    from fnmatch import fnmatch

    if name in BY_NAME or name in INTERNAL_FILES:
        return True
    return any(fnmatch(name, a) for s in SCHEMAS for a in s.aliases)


def _family(dtype: str, s: pd.Series) -> bool:
    if s.isna().all():
        return True
    if dtype == "ts_utc":
        return isinstance(s.dtype, pd.DatetimeTZDtype) and str(s.dt.tz) == "UTC"
    if dtype == "date":
        return pd.api.types.is_datetime64_any_dtype(s) and not isinstance(s.dtype, pd.DatetimeTZDtype)
    if dtype == "float":
        return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    if dtype == "int":
        return pd.api.types.is_integer_dtype(s) or (pd.api.types.is_float_dtype(s) and (s.dropna() % 1 == 0).all())
    if dtype == "bool":
        return pd.api.types.is_bool_dtype(s) or set(s.dropna().unique()) <= {True, False}
    if dtype == "string":
        return pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)
    return True


def validate(name: str, df: pd.DataFrame) -> list[str]:
    """Problems with ``df`` as dataset ``name``: missing required columns, wrong types, duplicate keys, a knowledge
    time that is not tz-aware UTC. An empty list means valid."""
    sc = BY_NAME[name]
    issues = []
    for col, spec in sc.columns.items():
        if col not in df.columns:
            if spec.required:
                issues.append(f"{name}: missing column {col!r}")
            continue
        if not _family(spec.dtype, df[col]):
            issues.append(f"{name}.{col}: expected {spec.dtype}, got {df[col].dtype}")
    if sc.knowledge_time and sc.knowledge_time in df and len(df) and \
            not isinstance(df[sc.knowledge_time].dtype, pd.DatetimeTZDtype):
        issues.append(f"{name}.{sc.knowledge_time}: knowledge time must be tz-aware UTC")
    key = [k for k in sc.key if k in df.columns]
    if key and len(key) == len(sc.key) and df.duplicated(key).any():
        issues.append(f"{name}: {int(df.duplicated(key).sum())} duplicate key(s) on {list(sc.key)}")
    return issues
