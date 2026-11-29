# SPEC-20 — Interactive Brokers adapter

> **Status:** specified, not built. Phases: **20a** connection, identity, contracts and a fake IB for tests;
> **20b** orders, fills and the contract suite; **20c** account currency and Flex reconciliation; **20d** gateway
> operations and the paper qualification run. IB facts below (ports, error codes, Flex fields) are written from IB's
> API documentation and the `ib_async` / `ib_insync` sources; each is re-checked against a paper account in 20d
> before anything trades.

**Motivation:** every layer up to execution is built and gated (SPEC-08, SPEC-19), but the only venues are the
paper and shadow brokers. A real account needs an adapter that implements our `Broker` protocol
(`execution/broker.py`) against Interactive Brokers.

We reviewed Omega (a "hedge fund in a box" built on a fork of `ib_insync`) as a candidate and did not adopt it:
- it pins `numpy==1.26.4` and `pandas<3`, which cannot coexist with our dependencies;
- `import omega` loads Zipline and tkinter at the top level;
- its order layer sizes and sends orders itself, which duplicates our portfolio → orders → OMS path.

Its bugs are still the best list of what goes wrong in an IB adapter, so each becomes an acceptance criterion here
(the ones Omega's own 1.4 and 2.0 release notes fixed are included):

| Omega problem | Where it bites | Our rule |
|---|---|---|
| Zipline limit orders sent with `lmt_price = stop`; stop-limit loses its limit | wrong price at the venue | §20.4 order mapping is total and tested per type (AC-20.4.1) |
| Backtest share counts sent as live orders | live book drifts from the model | the adapter sends only orders the OMS built from live positions (principle 1) |
| "Today" from the machine's local date | wrong session outside New York | every date is the NYSE session from `core/calendar` (AC-20.4.6) |
| Contract multiplier is a string (`price * "100"`) | options/futures sizing crashes | stocks and ETFs only; any multiplier ≠ 1 is refused (AC-20.3.3) |
| `int(value / price)` can be 0 and is still sent | 0-share orders | quantity < 1 is refused before submit (AC-20.4.2) |
| Positions matched by symbol | stock and option on one underlying collide | positions are keyed by IB `conId`, mapped to our symbols (AC-20.3.2) |
| Target sizing ignores working orders | double exposure | already handled by pre-trade reservations (SPEC-08 §08.3) |
| Order written to the DB only after IB answers | a crash leaves no record of a sent order | the OMS journals the intent first; `orderRef` = `client_order_id` (AC-20.4.3) |
| Fills recorded only while the process runs | market-on-open fills missed | executions are re-requested on every connect (AC-20.5.2) |
| "Update" = cancel then re-place, unchecked | two live orders, or none | no modify; replace only after a confirmed cancel (AC-20.4.5) |
| Percent sizing in a non-USD account (AUD account bought 350 shares, not 233) | wrong size | NAV is converted with IB's own rate, or the run halts (AC-20.6.1) |
| Mixed currencies summed | wrong NAV and P&L | refused (AC-20.6.2) |
| Commission currency guessed as USD | wrong costs | fills carry `currency` and `commission_currency` (AC-20.5.3) |
| `disconnect()` leaks pending requests into the next session | stale answers | disconnect fails every pending request (AC-20.1.3) |
| Fixed `sleep(2)` waits for market data and P&L | empty values | the adapter never needs market data to trade; waits are on events with timeouts |
| Flex download loops forever | hung job | bounded retries and a timeout (AC-20.7.2) |

## First principles
1. **The adapter adds no trading logic.** It translates our `Order` into an IB order and IB's answers into our
   `BrokerOrder`, `Fill` and `AccountSnapshot`. Sizing, risk and timing stay in the layers that are already tested
   and gated. Nothing in the adapter decides how much to buy.
2. **Fail closed.** An unresolved contract, an unknown position, a currency it cannot convert, a lost connection or
   an answer that does not echo the request stops trading for that run. Our preflight, reconciliation and kill switch
   already know how to halt; the adapter's job is to raise the right error.
3. **Our id travels with the order.** `client_order_id` goes into IB's `orderRef`, so after any crash or restart
   every IB order and execution maps back to our journal. A submit whose id IB already has returns the existing order
   and sends nothing.
4. **The broker's books are the truth; ours must agree.** Positions, open orders, executions and cash are read from
   IB, reconciled against the journal every run (SPEC-08), and against IB's end-of-day Flex statement (§20.7).
5. **Paper first, by the same code path.** The paper account runs exactly the adapter that will run live; the only
   differences are the port and the account id, and `assert_mode` checks both.
6. **Secrets stay in `.env`.** Account id and Flex token come from the environment, never from files in git, and
   the notifier and job logs already redact names containing `TOKEN` or `KEY`.

## 20.1 Connection (`execution/ib.py`) — phase 20a
- Built on `ib_async` (the maintained successor of `ib_insync`), exact version pinned in a new optional
  dependency group `ib`, imported lazily so nothing else needs it.
- `IBBroker(host, port, client_id, account_id, mode, timeout=10)`. Defaults: IB Gateway, `127.0.0.1`, port 4002
  for paper and 4001 for live (TWS: 7497 / 7496). One `client_id` per process; the daily run and any manual tool use
  different ids.
- `connect()` waits for the API handshake and the first valid order id, then loads a **fresh snapshot**: managed
  accounts, positions, open orders (all clients), executions and account values. Until that finishes, every read
  raises `StaleSnapshot`.
- Heartbeat: `reqCurrentTime` every 30 s while connected; a missed answer marks the connection lost.
- IB connectivity messages: 1100 (lost) → `BrokerDisconnected` and stale snapshot; 1101/1102 (restored) → full
  resync before any order. Informational farm messages (21xx) are logged, not raised.
- `disconnect()` fails every pending request with `BrokerDisconnected` (AC-20.1.3).
- No automatic reconnect inside a run. The run halts; the next run (or the job runner's retry) connects fresh. That
  keeps "what did we send before the drop" a reconciliation question, which SPEC-08 already answers.

## 20.2 Identity (`assert_mode`) — phase 20a
- `account_id` comes from `QF_IB_ACCOUNT` and must be among IB's managed accounts.
- Mode is checked three ways, all of which must agree: the configured mode, the port (paper ports vs live ports),
  and the account id (IB paper accounts start with `D`, e.g. `DU…`; to be confirmed in 20d).
- `assert_mode(Mode.LIVE)` against a paper account, or the reverse, raises `IdentityMismatch` (already consumed by
  `check_approval`).

## 20.3 Contracts (`execution/ib_contracts.py`) — phase 20a
- Our symbols are panel tickers; IB needs a `Contract`. The map is a stored dataset `ib_contracts`
  (`symbol, con_id, sec_type, primary_exchange, currency, multiplier, min_tick, qualified_at`), registered in
  `data/schema.py`.
- Qualification: `Stock(symbol, "SMART", currency)` with the primary exchange from the security master; IB's answer
  must be exactly one contract, `sec_type = STK`, the expected currency, multiplier 1 (or empty). Anything else is
  refused and reported (AC-20.3.1).
- Positions and executions are keyed by `con_id` and mapped back to our symbol. A position in a `con_id` we do not
  map (a manual trade, an option, a corporate-action child) is a reconciliation break, not silently ignored
  (AC-20.3.2).
- Scope: US-listed stocks and ETFs in one currency. Options, futures, CFDs and multi-leg orders are out of scope;
  a multiplier ≠ 1 is refused (AC-20.3.3).

## 20.4 Orders — phase 20b
- **Mapping** (`Order.order_type` → IB), total over `ORDER_TYPE_CAPABILITY`:

  | ours | IB order | tif | note |
  |---|---|---|---|
  | `MOO` | `MKT` | `OPG` | must reach IB before the opening auction cutoff; the daily job runs 07:30 ET |
  | `MKT` | `MKT` | `DAY` | |
  | `LMT` | `LMT` at `limit_price` rounded to the contract's `min_tick` | `DAY` | a price that is not on the tick grid after rounding is refused |
  | `MOC` | `MOC` | `DAY` | |

  Every IB order sets `account`, `orderRef = client_order_id`, `outsideRth = False`, `transmit = True`.
- **Quantity:** an integer ≥ 1; anything else raises `BrokerRejected` before contacting IB (AC-20.4.2).
- **Shorts:** a sell that would take the position below zero needs `Capability.SHORT`; without it the order is
  refused. Locate/borrow availability is checked from IB's shortable-shares data where available, otherwise the
  order is refused (fail closed).
- **Submit:** returns a `BrokerOrder` echoing `client_order_id`, symbol and signed quantity (`checked_submit` already
  enforces the echo). No answer within the timeout raises `SubmitTimeout`; the caller resolves it with `get_order`,
  which searches open orders and today's executions by `orderRef` (AC-20.4.3).
- **Idempotency:** a submit whose `client_order_id` already exists at IB (open, filled or cancelled today) returns
  that order and sends nothing (AC-20.4.4).
- **Cancel:** `cancel(client_order_id)` returns True only when IB confirms the cancel. There is no modify; a replace
  is cancel → confirmed → new order with a new id (AC-20.4.5).
- **State mapping:** IB statuses `PendingSubmit/PreSubmitted/Submitted` → `SUBMITTED`; partial fills →
  `PARTIALLY_FILLED`; `Filled` → `FILLED`; `Cancelled/ApiCancelled` → `CANCELED` (or `EXPIRED` for an unfilled
  `OPG` order after the open); `Inactive` and rejection errors → `REJECTED` with IB's reason.
- **Dates:** decision dates and "today" always come from `core/calendar` (NYSE sessions), never the machine's local
  date (AC-20.4.6).

## 20.5 Fills and commissions — phase 20b
- A `Fill` is built from an IB execution plus its commission report, joined by `execId`. A corrected execution
  (IB re-sends with a revised `execId`) replaces the original; fills are never double-counted (AC-20.5.1).
- `fills(since)` re-requests executions from IB, so fills that happened while we were disconnected (the normal case
  for market-on-open orders) are found on the next connect (AC-20.5.2). The API returns only recent executions;
  anything older comes from Flex (§20.7).
- `Fill` gains `currency` and `commission_currency` (additive fields with USD defaults, so paper/shadow fills and
  old journal entries stay valid) (AC-20.5.3).

## 20.6 Account and currency — phase 20c
- `account()` reads IB's account values for the account: `NetLiquidation`, `TotalCashValue`, `BuyingPower` in the
  account's **base currency**, plus the base currency itself.
- The strategy trades in USD. If the base currency is not USD, NAV is converted with IB's own `ExchangeRate` value
  for USD; if that value is missing or stale, the run halts (AC-20.6.1). Target weights × converted NAV ÷ USD price
  gives shares, so the Omega AUD example sizes to 233 shares, not 350.
- Positions or cash in a currency other than the base and USD are a reconciliation break; nothing sums values in
  different currencies (AC-20.6.2).

## 20.7 Flex reconciliation (`execution/ib_flex.py`) — phase 20c
- An IB Flex Web Service query (token in `QF_IB_FLEX_TOKEN`, query id in `QF_IB_FLEX_QUERY`) downloads the previous
  day's trades, positions and cash. The query must include `currency` and `fxRateToBase` on trades (the field Omega
  2.0 asks users to add); a statement without them is refused with instructions to edit the query.
- Bounded: at most N polls with back-off and an overall timeout; failure raises, it never hangs (AC-20.7.2). The raw
  XML is archived like any other fetch (SPEC-09), with the token redacted from the stored URL.
- Comparison against our journal for that session: every IB trade has a journal fill with the same `orderRef`, and
  the reverse; end-of-day positions and cash match. Breaks are journalled as `recon_break` and alert through the
  notifier (AC-20.7.1). A new CLI command `quantfund ib-reconcile --date` runs it, and a job in `configs/jobs.yaml`
  runs it each morning before `daily-trade`.

## 20.8 Operations — phase 20d
- IB Gateway runs headless under IBC (via `ib_async`'s IBC helper or a separately installed IBC); credentials live
  only in IBC's own config, never in this repository. The adapter never logs in.
- IB restarts or logs out the Gateway daily; the scheduled runs avoid that window, and a connection failure halts the
  run and alerts rather than retrying into the restart.
- `quantfund ib-check` (read-only): connects, prints the identity checks, account currency, positions mapped to our
  symbols, open orders and today's executions, and disconnects. Used before the first paper run and after any
  Gateway change.
- `daily-trade` uses the IB adapter when the config says `execution.broker: ib` (a new config field; adding it
  changes config hashes, so it lands together with a fresh approval, as any execution change should).

## 20.9 Testing and promotion — phase 20a–20d
- **Fake IB:** an in-process fake of the `ib_async` calls the adapter uses (connect, qualify, place/cancel, open
  orders, executions, commission reports, account values, positions, errors 1100/1102). CI never touches the
  network. Every scenario in the Omega table is a test against the fake.
- **Contract suite:** `IBBroker` over the fake passes `broker_contract_checks` (SPEC-08 AC-08.2.1) unchanged
  (AC-20.9.1).
- **Paper account smoke test** (manual, marked, skipped in CI): `ib-check`, one 1-share MOO order in a liquid ETF,
  cancel before the open, and a fill on a second day, recorded in `docs/` as evidence.
- **Promotion:** the IB paper account runs the normal SPEC-08 ladder: `qualify`, then ≥ 60 paper sessions with the
  promotion report, then a LIVE approval tied to the qualification report hash, then SPEC-19's production version.
  The adapter adds no shortcut.

## Out of scope
Options, futures and other multiplied instruments; multi-currency portfolios; bracket/conditional orders; streaming
market data for signals; intraday trading; any broker other than IB (the `Broker` protocol keeps that open).

## Acceptance criteria
| id | criterion |
|---|---|
| AC-20.1.1 | until the post-connect snapshot completes, `positions()`, `open_orders()` and `account()` raise `StaleSnapshot` |
| AC-20.1.2 | IB error 1100 marks the broker disconnected and stale; 1102 triggers a full resync before any submit is accepted |
| AC-20.1.3 | `disconnect()` fails every pending request with `BrokerDisconnected`; nothing from an old session reaches a new one |
| AC-20.2.1 | a paper account with `assert_mode(LIVE)`, a live port with a paper account id, or an account not in the managed list each raise `IdentityMismatch` |
| AC-20.3.1 | a symbol that qualifies to zero or several contracts, a non-STK type or the wrong currency is refused with the reason |
| AC-20.3.2 | positions are keyed by `con_id`; a stock and an option on the same underlying do not collide; an unmapped `con_id` is a reconciliation break |
| AC-20.3.3 | a contract with multiplier ≠ 1 is refused |
| AC-20.4.1 | each of MOO, MKT, LMT, MOC maps to the IB order in §20.4 (type, tif, price); a limit price is rounded to `min_tick` |
| AC-20.4.2 | quantity < 1 (including a sizing result of 0) raises `BrokerRejected` without contacting IB |
| AC-20.4.3 | every IB order carries `orderRef = client_order_id`; after a simulated crash between submit and answer, `get_order` finds the order by `orderRef` |
| AC-20.4.4 | re-submitting an id IB already has (open, filled or cancelled today) returns the existing order and places nothing |
| AC-20.4.5 | `cancel` returns True only on IB's confirmation; there is no modify call |
| AC-20.4.6 | with the machine clock in Asia/Kuala_Lumpur after the New York close, decision dates are the NYSE session, not the local date |
| AC-20.5.1 | an execution and its correction produce one fill; commission reports join by `execId` |
| AC-20.5.2 | a fill that happened while disconnected is returned by `fills()` after the next connect |
| AC-20.5.3 | fills carry `currency` and `commission_currency`; existing journals without them still load |
| AC-20.6.1 | in a non-USD base account, NAV is converted with IB's rate (the 35%-of-a-100-USD-stock in AUD case sizes 233 shares); a missing rate halts the run |
| AC-20.6.2 | a position or cash balance in a third currency is a reconciliation break; no code path sums values across currencies |
| AC-20.7.1 | a Flex statement with a trade missing from the journal, or a journal fill missing from the statement, yields a `recon_break` and an alert |
| AC-20.7.2 | a Flex download that never completes stops after its timeout with an error; a statement without `currency`/`fxRateToBase` is refused |
| AC-20.9.1 | `IBBroker` over the fake IB passes every `broker_contract_checks` check |
