# SPEC-20 — Broker adapters: Interactive Brokers, Alpaca, moomoo

> **Status:** implemented against in-process fake venues; not yet run against a real account (20e's paper runs and
> the *verify* items need your accounts). Built:
> - `execution/venues/base.py`: `VenueAdapter`, `VenueMap`, `RateLimiter`, New York clock helpers;
> - `alpaca.py` (plain HTTPS, no SDK), `ib.py` (`ib_async` 2.1.0), `moomoo.py` (`moomoo-api` 10.12.7208): API names
>   were checked against those exact versions, which are pinned in the optional groups `ib` and `moomoo`;
> - `fakes.py` (one fake per venue), `reconcile.py` (end-of-day comparator, IB Flex client), `factory.py`;
> - config `execution.venue` (`broker`, `mode`, `account`, `open_style`, `allow_short`, `max_order_notional`,
>   `host`, `port`, `client_id`, `security_firm`); `run-daily` uses it; CLI `venue-check`, `venue-qualify`,
>   `venue-reconcile`; jobs `venue-reconcile` and `daily-trade-after-open` (disabled).
>
> Venue facts come from each broker's documentation, read on 2026-11-29. Items marked *verify* were missing or
> ambiguous in the docs and are confirmed on a paper or small live account before anything trades.

**Motivation:** every layer up to execution is built and gated (SPEC-08, SPEC-19), but the only venues are the
paper and shadow brokers. Real accounts need adapters that implement our `Broker` protocol
(`execution/broker.py`). Three brokers cover the realistic choices:
- **Interactive Brokers:** the broadest market access and the deepest API;
- **Alpaca:** an API-first US broker with the cleanest order model;
- **moomoo:** widely used in Malaysia (`SecurityFirm.FUTUMY`), with an API through its OpenD gateway.

We reviewed Omega (a "hedge fund in a box" built on a fork of `ib_insync`) as an IB candidate and did not adopt it:
- it pins `numpy==1.26.4` and `pandas<3`, which cannot coexist with our dependencies;
- `import omega` loads Zipline and tkinter at the top level;
- its order layer sizes and sends orders itself, duplicating our portfolio → orders → OMS path.

Its bugs are still the best list of what goes wrong in a broker adapter. Each becomes a rule that **every** venue
must pass (the ones Omega's own 1.4 and 2.0 release notes fixed are included):

| Omega problem | Where it bites | Our rule (all venues) |
|---|---|---|
| Zipline limit orders sent with `lmt_price = stop`; stop-limit loses its limit | wrong price at the venue | the order mapping is total and tested per type and venue (AC-20.1.4) |
| Backtest share counts sent as live orders | live book drifts from the model | adapters send only orders the OMS built from live positions (principle 1) |
| "Today" from the machine's local date | wrong session outside New York | every date is the NYSE session from `core/calendar` (AC-20.1.6) |
| Contract multiplier is a string (`price * "100"`) | options/futures sizing crashes | stocks and ETFs only; any multiplier ≠ 1 is refused (AC-20.1.3) |
| `int(value / price)` can be 0 and is still sent | 0-share orders | quantity < 1 is refused before contacting the venue (AC-20.1.5) |
| Positions matched by symbol | stock and option on one underlying collide | positions are keyed by the venue's instrument id and mapped to our symbols (AC-20.1.2) |
| Target sizing ignores working orders | double exposure | already handled by pre-trade reservations (SPEC-08 §08.3) |
| Order written to the DB only after the broker answers | a crash leaves no record of a sent order | the OMS journals the intent first; our id travels in the venue's client-id field (AC-20.1.7) |
| Fills recorded only while the process runs | market-on-open fills missed | fills are re-read from the venue on every connect (AC-20.1.8) |
| "Update" = cancel then re-place, unchecked | two live orders, or none | no modify; replace only after a confirmed cancel (AC-20.1.9) |
| Percent sizing in a non-USD account (AUD account bought 350 shares, not 233) | wrong size | NAV is converted with the venue's own rate, or the run halts (AC-20.1.10) |
| Mixed currencies summed | wrong NAV and P&L | refused (AC-20.1.11) |
| Commission currency guessed as USD | wrong costs | fills carry `currency` and `commission_currency` (AC-20.1.12) |
| `disconnect()` leaks pending requests into the next session | stale answers | disconnect fails every pending request (AC-20.1.13) |
| Fixed `sleep(2)` waits for market data and P&L | empty values | adapters never need market data to trade; waits are on events or polls with timeouts |
| Flex download loops forever | hung job | every venue call has a timeout and bounded retries (AC-20.6.2) |

## First principles
1. **An adapter adds no trading logic.** It translates our `Order` into the venue's order and the venue's answers
   into our `BrokerOrder`, `Fill` and `AccountSnapshot`. Sizing, risk and timing stay in the layers that are already
   tested and gated. Nothing in an adapter decides how much to buy.
2. **Fail closed.** An unresolved instrument, an unknown position, a currency that cannot be converted, a lost
   connection, an order type the venue lacks or an answer that does not echo the request stops trading for that run.
   Our preflight, reconciliation and kill switch already know how to halt; the adapter's job is to raise the right
   error.
3. **Our id travels with the order.** `client_order_id` goes into each venue's client-id field, so after any crash
   or restart every venue order and fill maps back to our journal. A submit whose id the venue already has returns
   the existing order and sends nothing.
4. **The broker's books are the truth; ours must agree.** Positions, open orders, fills and cash are read from the
   venue, reconciled against the journal every run (SPEC-08), and against the venue's end-of-day records (§20.6).
5. **The environment is always explicit.** Paper and live are separate credentials or flags, checked against the
   account itself. No call relies on a venue default. This matters on moomoo, whose `place_order` defaults to the
   live environment.
6. **Paper first, by the same code path.** Paper runs exactly the adapter that will run live; `assert_mode` checks
   that the account matches the approved stage.
7. **Secrets stay in `.env`.** Keys, account ids and tokens come from the environment, never from files in git; the
   notifier and job logs already redact names containing `KEY`, `TOKEN` or `SECRET`.
8. **The backtest's fill model is the reference.** Where a venue cannot execute the way the backtest assumes (moomoo
   has no market-on-open order for US stocks), the substitute is explicit, configured, and its cost against the open
   is measured by TCA (§20.5.3). It never happens silently.

## 20.1 Shared adapter framework (`execution/venues/`) — phase 20a
- **`VenueAdapter`** base: implements the `Broker` protocol around a small per-venue `Transport` (the only part that
  does I/O), so the shared rules below live in one place and every venue inherits them.
- **Venue symbol map:** a stored dataset `venue_instruments` (`venue, symbol, venue_id, venue_code, currency,
  multiplier, min_tick, shortable, qualified_at`) registered in `data/schema.py`. It maps our panel symbols to each
  venue's id: IB `conId`, Alpaca `asset_id`, moomoo code such as `US.AAPL`. It is built by a qualification step and
  checked against the security master. An ambiguous or unresolved symbol is refused (AC-20.1.1).
- **Positions** are keyed by the venue id and mapped back to our symbols. A position we do not map (a manual trade,
  an option, a corporate-action child) is a reconciliation break, not silently ignored (AC-20.1.2).
- **Scope:** US-listed stocks and ETFs, whole shares, in USD. A multiplier ≠ 1 is refused (AC-20.1.3). Fractional
  shares are disabled even where a venue offers them, because the backtest trades whole shares.
- **Order mapping:** a total function from `Order.order_type` (MOO, MKT, LMT, MOC) to each venue's order, per the
  capability matrix (§20.2). An unsupported type raises `UnsupportedCapability` before contacting the venue
  (AC-20.1.4). Limit prices are rounded to the venue's tick rules, and refused if they are not on the grid after
  rounding.
- **Quantity:** an integer ≥ 1; anything else raises `BrokerRejected` without contacting the venue (AC-20.1.5).
- **Dates:** decision dates and "today" always come from `core/calendar` (NYSE sessions), never the machine's local
  date (AC-20.1.6).
- **Client id:** every venue order carries our `client_order_id` (20 hex characters, which fits every venue's field).
  `get_order(client_order_id)` finds an order after a crash between submit and answer (AC-20.1.7). Re-submitting a
  known id returns the existing order and places nothing (AC-20.1.7).
- **Fills:** re-read from the venue on every connect, so fills while disconnected are found (AC-20.1.8). Corrections
  replace originals; fills are never double-counted.
- **Cancel:** returns True only on the venue's confirmation; there is no modify (AC-20.1.9).
- **Currency:** if the account's base currency is not USD, NAV is converted with the venue's own rate; a missing or
  stale rate halts the run (AC-20.1.10). Cash or positions in a third currency are a reconciliation break; no code
  path sums values across currencies (AC-20.1.11).
- **Fill fields:** `Fill` gains `currency`, `commission_currency` and `venue` (additive fields with defaults, so
  paper/shadow fills and old journals stay valid) (AC-20.1.12).
- **Disconnect** fails every pending request with `BrokerDisconnected` (AC-20.1.13).
- **Rate limits:** each transport has a client-side limiter set below the venue's published limit; a limit hit is
  retried with back-off, never a busy loop.
- **Config:** `execution.broker: paper | shadow | ib | alpaca | moomoo` and `execution.venue_account` (the expected
  account id). Adding these fields changes config hashes, so they land together with fresh approvals, as any
  execution change should.

## 20.2 Capability matrix

| | Interactive Brokers | Alpaca | moomoo |
|---|---|---|---|
| connection | IB Gateway / TWS socket via `ib_async` | REST + `trade_updates` websocket via `alpaca-py` | OpenD gateway (local, port 11111 in examples) via moomoo's Python SDK |
| paper vs live | separate accounts and ports | separate keys and base URLs | `TrdEnv.SIMULATE` vs `TrdEnv.REAL` on every call |
| our id field | `orderRef` | `client_order_id` (≤ 128 chars, lookup endpoint) | `remark` (≤ 64 bytes, returned on queries and pushes) |
| MOO | `MKT` + `tif OPG` | `market` + `time_in_force opg` (cutoff 09:28 ET) | **no** (no US auction orders documented) |
| MOC | `MOC` | `market` + `cls` (cutoff 15:50 ET) | **no** |
| MKT / LMT | yes / yes | yes / yes | yes (RTH only; a price argument is still required) / `NORMAL` |
| shorts | yes, locate checked | `shortable` + `borrow_status` on the asset | `SELL` opens a short where the account allows it (*verify*) |
| fills while away | `reqExecutions` (recent only) | account activities, type `FILL` | `deal_list_query` (today, live only); history query for older fills |
| end-of-day record | Flex statement | account activities | history order and deal queries |
| paper caveats | none known | random partial fills 10% of the time; no borrow fees | `NORMAL`/`MARKET` only, `DAY` only, **no fill queries**; US paper via API being phased out (*verify*) |
| Malaysia | IB serves Malaysian residents (*verify*) | anyone can open a paper-only account; live eligibility not stated (*verify*) | `SecurityFirm.FUTUMY`; US trading through Moomoo MY via API (*verify*) |

## 20.3 Interactive Brokers (`execution/venues/ib.py`) — phase 20c
- **Library:** `ib_async` (the maintained successor of `ib_insync`), exact version pinned in an optional dependency
  group `ib`, imported lazily.
- **Connection:** IB Gateway on `127.0.0.1`, port 4002 for paper and 4001 for live (TWS: 7497 / 7496); one
  `client_id` per process. `connect()` waits for the handshake and the first valid order id, then loads a fresh
  snapshot (managed accounts, positions, open orders for all clients, executions, account values). Until that
  finishes, every read raises `StaleSnapshot` (AC-20.3.1).
- **Heartbeat:** `reqCurrentTime` every 30 s. IB message 1100 (connectivity lost) → `BrokerDisconnected` and stale;
  1101/1102 (restored) → full resync before any order (AC-20.3.2). Informational farm messages (21xx) are logged.
  There is no automatic reconnect inside a run: the run halts and the next run connects fresh.
- **Identity:** `QF_IB_ACCOUNT` must be among the managed accounts. The configured mode, the port and the account id
  (IB paper accounts start with `D`, *verify*) must all agree; otherwise `IdentityMismatch` (AC-20.3.3).
- **Instruments:** `Stock(symbol, "SMART", "USD")` with the primary exchange from the security master; IB must
  return exactly one contract, `STK`, USD, multiplier 1. Positions and executions are keyed by `conId`.
- **Orders:** MOO → `MKT` + `OPG`; MKT → `MKT` + `DAY`; LMT → `LMT` at `limit_price` rounded to `minTick` + `DAY`;
  MOC → `MOC`. Every order sets `account`, `orderRef = client_order_id`, `outsideRth = False`, `transmit = True`.
- **States:** `PendingSubmit/PreSubmitted/Submitted` → `SUBMITTED`; partial → `PARTIALLY_FILLED`; `Filled` →
  `FILLED`; `Cancelled/ApiCancelled` → `CANCELED` (or `EXPIRED` for an unfilled `OPG` order after the open);
  `Inactive` and rejections → `REJECTED` with IB's reason.
- **Fills:** executions joined to commission reports by `execId`; a corrected execution replaces the original.
- **Account:** `NetLiquidation`, `TotalCashValue`, `BuyingPower` in the base currency; non-USD bases are converted
  with IB's `ExchangeRate` value for USD.
- **Gateway:** IB Gateway runs headless under IBC, with credentials only in IBC's own config. IB restarts or logs out
  the Gateway daily; scheduled runs avoid that window.

## 20.4 Alpaca (`execution/venues/alpaca.py`) — phase 20b
- **Library:** `alpaca-py`, exact version pinned in an optional dependency group `alpaca`, imported lazily.
- **Connection:** REST at `https://paper-api.alpaca.markets` (paper) or `https://api.alpaca.markets` (live), headers
  `APCA-API-KEY-ID` / `APCA-API-SECRET-KEY` from `QF_ALPACA_KEY_ID` / `QF_ALPACA_SECRET` (paper and live keys are
  different). The `trade_updates` websocket is optional; the adapter is correct with REST polling alone, so a dropped
  stream never loses a fill.
- **Identity:** `GET /v2/account`: `account_number` must equal the configured account, `status` must be active and
  `trading_blocked` false. The base URL decides paper vs live and must match the approved stage (AC-20.4.1).
- **Instruments:** `GET /v2/assets/{symbol}`: `tradable` and `status = active` required; `asset_id` stored in the
  venue map; `shortable` and `borrow_status` recorded. A short needs `shortable` and `borrow_status =
  easy_to_borrow`, otherwise it is refused.
- **Orders:** MOO → `type market`, `time_in_force opg`; MKT → `market` + `day`; LMT → `limit` + `day` with
  `limit_price` at 2 decimals (4 below $1.00); MOC → `market` + `cls`. Every order sets `client_order_id`,
  `extended_hours = false` and a whole-share `qty` (never `notional`).
- **Auction cutoffs:** an `opg` order is refused locally if submitted between 09:28 and 19:00 ET (Alpaca would reject
  it); our daily job submits at 07:30 ET. An unfilled `opg` order is cancelled after the open → `EXPIRED`
  (AC-20.4.2).
- **States:** `new/accepted/pending_new` → `SUBMITTED`; `partially_filled` → `PARTIALLY_FILLED`; `filled` →
  `FILLED`; `canceled` → `CANCELED`; `expired/done_for_day` → `EXPIRED`; `rejected` → `REJECTED`. Any other status
  (`held`, `suspended`, `pending_review`, …) halts with the status named, rather than being guessed (AC-20.4.3).
- **Idempotency:** `GET /v2/orders:by_client_order_id` before every submit; a found order is returned and nothing is
  sent.
- **Fills:** account activities of type `FILL` (fields `id`, `order_id`, `symbol`, `side`, `qty`, `price`,
  `cum_qty`, `leaves_qty`, `transaction_time`), paged with `page_token`; joined to our orders through the order's
  `client_order_id`.
- **Account:** `equity`, `cash`, `buying_power`, `currency`, `multiplier`, `shorting_enabled`. A non-USD `currency`
  halts the run (Alpaca accounts are USD; anything else is unexpected).
- **Paper caveats:** Alpaca's paper venue fills only marketable orders, randomly partial-fills 10% of the time and
  charges no borrow fees. Paper qualification treats partial fills as normal and compares costs against the cost
  model with that in mind.

## 20.5 moomoo (`execution/venues/moomoo.py`) — phase 20d
### 20.5.1 Connection and identity
- **Library:** moomoo's official Python SDK (package name *verify*), exact version pinned in an optional group
  `moomoo`, imported lazily. It talks to **OpenD**, moomoo's gateway, which runs locally (examples use
  `127.0.0.1:11111`) and holds the login. The adapter never logs in.
- **Context:** `OpenSecTradeContext(filter_trdmarket=TrdMarket.US, host, port, security_firm=...)` with the firm
  from config (`FUTUMY` for Moomoo Malaysia, `FUTUINC` for Moomoo US, …).
- **Environment:** every call passes `trd_env` explicitly (`SIMULATE` or `REAL`) and the configured `acc_id`; the
  adapter refuses to start if either is unset. A test proves no code path calls the SDK without them (AC-20.5.1).
- **Unlock:** live trading needs `unlock_trade` with the trade password, which is read from `QF_MOOMOO_TRADE_PWD`
  (redacted everywhere) or done by the operator in OpenD's own interface. Paper needs no unlock.
- **Identity:** the configured `acc_id` must be in the account list for that environment and firm; otherwise
  `IdentityMismatch`.

### 20.5.2 Orders
- **Codes:** `US.<SYMBOL>` from the venue map; our `client_order_id` goes in `remark`.
- **MKT** → `OrderType.MARKET`, `TimeInForce.DAY`, `session = RTH`. The SDK requires a price argument even for market
  orders; the adapter passes the order's `ref_price`, which moomoo ignores for market orders (*verify*).
- **LMT** → `OrderType.NORMAL` at `limit_price` (2 decimals, 4 below $1.00), `DAY`, `RTH`.
- **MOO and MOC** → `UnsupportedCapability`. moomoo documents no US auction orders. The open substitute in §20.5.3
  is the only way a MOO-based strategy runs on moomoo.
- **Shorts:** `TrdSide.SELL` below zero opens a short where the account allows it (*verify*); without
  `Capability.SHORT` such an order is refused.
- **Idempotency:** before each submit, `order_list_query` for today is searched by `remark`; a found order is
  returned and nothing is sent.
- **States:** `WAITING_SUBMIT/SUBMITTING/SUBMITTED` → `SUBMITTED`; `FILLED_PART` → `PARTIALLY_FILLED`; `FILLED_ALL`
  → `FILLED`; `CANCELLED_PART/CANCELLED_ALL` → `CANCELED`; `FAILED/DISABLED` → `REJECTED`; `DELETED` → `CANCELED`.
- **Rate limits:** placing orders is limited to 15 requests per 30 s per account, at least 0.02 s apart; queries with
  `refresh_cache=True` to 10 per 30 s. The transport limits itself below both (AC-20.5.3).

### 20.5.3 Open execution without MOO
A MOO strategy's backtest fills at the official open. On moomoo the configured substitute is
`execution.open_style: market_after_open` (the only one at first): a scheduled job submits `MARKET` + `DAY` orders at
09:31 ET, after the opening auction. The substitute is explicit and measured:
- the strategy config must name it; a MOO order reaching the moomoo adapter without it is `UnsupportedCapability`;
- TCA records each fill's price against the official open, and the paper qualification report shows that
  difference, so the cost of not having MOO is known before LIVE;
- the backtest's fill model is not changed to flatter the venue; the difference is a cost, not a new baseline.

### 20.5.4 Fills, account and currency
- **Fills:** `deal_list_query` (today, live only) and the history deal query (older), keyed by deal id and joined to
  our orders through `remark`. On paper, where moomoo has no fill queries, fills are derived from order status
  (`dealt_qty`, `dealt_avg_price`, *verify field names*), and are marked `derived` in the journal (AC-20.5.2).
- **Account:** `accinfo_query(currency=Currency.USD)`: `total_assets`, `power`, `us_cash`, `currency`,
  `risk_status`. A Moomoo MY account may be MYR-based: NAV is converted with the rate moomoo reports, or the run
  halts (the shared rule, AC-20.1.10). `cash` is obsolete in the docs and is not used.
- **Positions:** `position_list_query`: `code`, `qty`, `can_sell_qty`, `position_side`. `qty` and `can_sell_qty`
  differ when shares are frozen by working orders; reconciliation uses `qty`, and pre-trade uses `can_sell_qty` for
  sells.

### 20.5.5 Paper limits
moomoo's paper environment supports only `NORMAL` and `MARKET` orders, `DAY` validity, no fill queries, no fees and
no overnight session, and the docs say US paper trading through the API is being phased out (*verify*). So:
- the moomoo paper run proves connection, identity, order mapping, idempotency and state handling;
- cost and fill-quality evidence comes from a small **live** pilot (`execution.max_notional` cap, one liquid ETF,
  whole shares), run as SPEC-08's canary stage with its own approval, before full LIVE.

## 20.6 Reconciliation (`execution/venues/reconcile_*.py`) — phase 20e
- Each venue provides an end-of-day record: IB's Flex statement, Alpaca's account activities, moomoo's history order
  and deal queries. A shared comparator checks it against our journal for that session: every venue fill has a
  journal fill with the same client id, and the reverse; end-of-day positions and cash match. Breaks are journalled
  as `recon_break` and alert through the notifier (AC-20.6.1).
- **IB Flex:** token `QF_IB_FLEX_TOKEN`, query id `QF_IB_FLEX_QUERY`. The query must include `currency` and
  `fxRateToBase` on trades; a statement without them is refused with instructions to edit the query. The raw XML is
  archived (SPEC-09) with the token redacted from the stored URL.
- **Every download** has bounded polls, back-off and an overall timeout; failure raises, never hangs (AC-20.6.2).
- CLI: `quantfund venue-reconcile --venue <ib|alpaca|moomoo> --date`; a job in `configs/jobs.yaml` runs it each
  morning before `daily-trade`.

## 20.7 Operations — phase 20e
- `quantfund venue-check --venue <name>` (read-only): connects, prints the identity checks, environment, account
  currency, positions mapped to our symbols, open orders and today's fills, then disconnects. Used before the first
  paper run and after any gateway or key change.
- Gateways (IB Gateway under IBC, moomoo OpenD) are run and logged in by the operator; their credentials live only in
  their own configs.
- Only one venue per state folder. A strategy moving venues gets a new state folder, a new approval and a new
  production version, so its record never mixes venues.

## 20.8 Testing and promotion — phases 20a–20e
- **Fake venues:** one in-process fake per venue (the SDK calls each adapter uses, including errors, partial fills,
  disconnects and rate-limit answers). CI never touches the network. Every row of the Omega table is a test, run
  against all three fakes through one shared conformance suite (AC-20.8.1).
- **Contract suite:** each adapter over its fake passes `broker_contract_checks` (SPEC-08 AC-08.2.1) unchanged
  (AC-20.8.2).
- **Smoke tests** (manual, marked, skipped in CI): `venue-check`, one 1-share order in a liquid ETF, a cancel, and a
  fill on a second day, recorded in `docs/` as evidence for each venue.
- **Promotion:** each venue runs the normal SPEC-08 ladder: `qualify`, ≥ 60 paper sessions with the promotion report
  (moomoo: paper evidence plus the live pilot of §20.5.5), a LIVE approval tied to the qualification report hash,
  then SPEC-19's production version. No venue gets a shortcut.

## Implementation notes (decisions made while building)
- **Config hashes:** `execution.venue` defaults to `None` and is left out of the hash when unset, so every existing
  config, lock and approval keeps its hash; setting a venue changes the hash, as an execution change should.
- **Market orders outside regular hours:** the runner's orders are `MKT`. Outside 09:30–16:00 ET they become
  market-on-open with `open_style: moo` (IB, Alpaca), or are refused with `open_style: after_open` (moomoo), whose
  scheduled job runs at 09:31 ET. An `LMT` order without a limit price is priced at its `ref_price`.
- **Instruments:** qualified on first use and saved to `venue_instruments.json`; `venue-qualify` pre-builds the map
  for a universe. moomoo's trade context cannot look instruments up, so it accepts well-formed `US.<SYMBOL>` codes
  (*verify*).
- **Shorts:** allowed only with `allow_short` and a venue-confirmed borrow (`shortable` and
  `borrow_status = easy_to_borrow` on Alpaca). IB and moomoo report no borrow data through the calls used, so shorts
  stay refused there until a borrow check is added.
- **moomoo fills:** deal rows carry no commission, so moomoo fills report 0 commission and reconciliation compares
  cash. On paper, one derived fill is reported per order once it closes, so a growing partial fill is never counted
  twice.
- **IB corrections:** the latest revision of an execution wins in `fills()`. A correction arriving after the original
  was already journalled shows up in end-of-day reconciliation as a quantity or position break, not silently.
- **Reconciliation timing:** `venue-reconcile` runs after `daily-trade` (which ingests the previous session's fills)
  and before the open, for the previous session.

## Out of scope
Options, futures and other multiplied instruments; fractional shares; multi-currency portfolios; bracket,
conditional, trailing and algorithmic (TWAP/VWAP) orders; streaming market data for signals; intraday trading;
markets other than US equities (moomoo's HK and Malaysian markets, IB's global markets) until a strategy needs them.

## Acceptance criteria
| id | criterion |
|---|---|
| AC-20.1.1 | a symbol that maps to zero or several venue instruments, a non-stock type or the wrong currency is refused with the reason, on every venue |
| AC-20.1.2 | positions are keyed by the venue id; an unmapped venue position is a reconciliation break |
| AC-20.1.3 | an instrument with multiplier ≠ 1 is refused |
| AC-20.1.4 | each supported order type maps per §20.2–20.5 (type, time in force, price rounding); an unsupported type raises `UnsupportedCapability` without contacting the venue |
| AC-20.1.5 | quantity < 1 (including a sizing result of 0) raises `BrokerRejected` without contacting the venue |
| AC-20.1.6 | with the machine clock in Asia/Kuala_Lumpur after the New York close, decision dates are the NYSE session, not the local date |
| AC-20.1.7 | every venue order carries our id in the venue's client-id field; after a simulated crash between submit and answer, `get_order` finds it; re-submitting a known id places nothing |
| AC-20.1.8 | a fill that happened while disconnected is returned by `fills()` after the next connect; a corrected fill replaces the original |
| AC-20.1.9 | `cancel` returns True only on the venue's confirmation; no adapter exposes a modify |
| AC-20.1.10 | in a non-USD base account, NAV is converted with the venue's rate (the 35%-of-a-100-USD-stock in AUD case sizes 233 shares); a missing rate halts the run |
| AC-20.1.11 | cash or a position in a third currency is a reconciliation break; no code path sums values across currencies |
| AC-20.1.12 | fills carry `currency`, `commission_currency` and `venue`; existing journals without them still load |
| AC-20.1.13 | `disconnect()` fails every pending request with `BrokerDisconnected` |
| AC-20.3.1 | IB: until the post-connect snapshot completes, `positions()`, `open_orders()` and `account()` raise `StaleSnapshot` |
| AC-20.3.2 | IB: message 1100 marks the broker disconnected and stale; 1102 triggers a full resync before any submit is accepted |
| AC-20.3.3 | IB: a paper account with `assert_mode(LIVE)`, a live port with a paper account id, or an account outside the managed list each raise `IdentityMismatch` |
| AC-20.4.1 | Alpaca: live keys against the paper URL (or the reverse), a different `account_number` or `trading_blocked` each raise `IdentityMismatch` |
| AC-20.4.2 | Alpaca: an `opg` order submitted between 09:28 and 19:00 ET is refused locally; an unfilled `opg` order becomes `EXPIRED` after the open |
| AC-20.4.3 | Alpaca: an order status outside the mapping (`held`, `suspended`, …) halts the run with the status named |
| AC-20.5.1 | moomoo: every SDK call passes `trd_env` and `acc_id` explicitly; the adapter refuses to start without them |
| AC-20.5.2 | moomoo: on paper, fills are derived from order status and marked `derived`; on live they come from deal queries |
| AC-20.5.3 | moomoo: a burst of 20 orders stays within 15 per 30 s and 0.02 s spacing |
| AC-20.5.4 | moomoo: a MOO order without `execution.open_style` configured raises `UnsupportedCapability`; with it, orders go out after the open and TCA records each fill against the official open |
| AC-20.6.1 | a venue's end-of-day record with a fill missing from the journal, or a journal fill missing from the record, yields a `recon_break` and an alert |
| AC-20.6.2 | an end-of-day download that never completes stops after its timeout with an error; an IB Flex statement without `currency`/`fxRateToBase` is refused |
| AC-20.8.1 | the shared conformance suite (every row of the Omega table) passes against all three fake venues |
| AC-20.8.2 | each adapter over its fake passes every `broker_contract_checks` check |
