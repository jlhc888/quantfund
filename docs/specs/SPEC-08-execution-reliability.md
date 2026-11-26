# SPEC-08 — Execution reliability & live operations v2

> **Status:** implemented in Phase 0 (§08.1, §08.3, §08.5 reservations, §08.6) and Phase 2 (§08.2, §08.4, §08.5 rules, §08.7–§08.10).
> **Findings from implementation:**
> - **Parity replay is exact.** Live runner + ShadowBroker vs `run_backtest` over 500 sessions with splits: identical targets, return correlation 1.0, cumulative difference about 1e-11 bps.
> - **D7.** The backtest must size at the decision close, because that's where a live system fixes its share counts.
> - **OPG expiry.** Market-on-open remainders expire at the open, which makes the backtest's `residual_policy="drop"` the live-equivalent setting.

**Supersedes parts of SPEC-06** (§06.5, §06.6, §06.7, §06.8). Fixes defects D2–D5 (`07_improvement_plan.md §7.2`).
**Sources:** ml4t-live (`persistence.py`, `safety.py`, `protocols.py`, `brokers/ib.py`, `brokers/alpaca.py`), StockSharp (`IMessageAdapter`, `IRiskRule`), Vibe-Trading (mandate, HALT, audit ledger), QuantHedgeFund (governance TTL), qlib (`Exchange` volume threshold), QuantDinger (deviation report), rust-finance (WAL), design-data-infra-for-agents-labs (`UNKNOWN_OUTCOME`).

## First principles
1. A side effect at a counterparty cannot be rolled back. So **record intent before acting, record the result after, and resolve any intent-without-result by asking the counterparty**. Never guess.
2. Reconcile **belief vs. report**, where belief = last confirmed snapshot + journaled fills since + still-working orders.
3. A limit applies to every book that is **reachable**: current positions plus working orders.
4. A backtest that fills more than the market offered is fiction. Fills are capped by participation.
5. Evidence for promotion must come from the production code path running forward (shadow), filled with the **same** model as the backtest.

## 08.1 Persistence: atomic state, writer lock, hash-chained journal (`core/persist.py`)
```python
class CorruptStateError(RuntimeError): ...
class ConcurrentWriter(RuntimeError): ...

class AtomicJSON:
    """temp file -> fsync -> os.replace -> fsync(dir). File mode 0o600. Payload wrapped with
    {generation, sha256, payload}; checksum verified on load."""
    def __init__(self, path: Path)
    def load(self) -> tuple[dict, int] | None          # (payload, generation) or None if absent
    def save(self, payload: dict, expected_generation: int | None) -> int  # compare-and-swap on generation

class WriterLock:                                     # fcntl.flock(LOCK_EX | LOCK_NB) on <state_dir>/.lock
    def __enter__(self) -> "WriterLock"; def __exit__(self, *exc)   # raises ConcurrentWriter if held

class Journal:                                        # contract C6; append-only JSONL, fsync per append
    def append(self, event: str, **payload) -> dict   # line = {seq, ts, prev_hash, hash, event, payload}
    def validate(self) -> tuple[int, str]             # (last_seq, head_hash); raises CorruptStateError on a broken chain
    def since(self, seq: int = 0) -> Iterator[dict]
    def rotate(self, archive_dir: Path) -> None       # monthly; new file starts with prev_hash = old head
```
`hash = sha256(prev_hash ‖ canonical_json(seq, ts, event, payload))`.

**Contract C6: journal events, in order per run.**
`run_started(as_of, config_hash, code_rev)` → `preflight_completed(checks)` → `decision_computed(targets, orders)` → per order: `order_intent(coid, order)` → *[broker.submit]* → `order_submitted(coid, broker_order_id)` | `order_rejected(coid, reason)` | `order_unknown(coid, error)` → `run_completed(nav_after)`. Out-of-band events: `fill(coid, qty, price, ts)`, `kill_switch(level, reason)`, `approval(...)`, `recon_break(report)`.

**Recovery rule.** At startup, for every `order_intent` with no terminal event, call `broker.get_order(coid)`:
- if found → journal `order_submitted(recovered=True)`;
- if not found after the broker reports a fresh snapshot → journal `order_abandoned`;
- if the broker is unreachable → **halt**.

The idempotency gate keys on `run_completed(as_of)`, not on any earlier event. `decisions.jsonl` (SPEC-06) becomes a derived view over the journal.

* **AC-08.1.1** A crash injected after each write stage (property test over every crash point), followed by a restart, yields zero duplicate submissions and a consistent state.
* **AC-08.1.2** A second runner on the same `state_dir` exits with `ConcurrentWriter` and writes nothing.
* **AC-08.1.3** Modifying or truncating any journal line makes `validate()` raise, and preflight fail closed.
* **AC-08.1.4** A corrupt `AtomicJSON` file raises `CorruptStateError` and is never silently reset.
* **AC-08.1.5** The kill-switch latch, paper-broker state and positions snapshot all use `AtomicJSON`.

## 08.2 Broker protocol v2 (`execution/broker.py`)
```python
class Mode(StrEnum): SHADOW = "shadow"; PAPER = "paper"; LIVE = "live"
class Capability(StrEnum): MARKET="market"; LIMIT="limit"; MOO="moo"; MOC="moc"; LOO="loo"; SHORT="short"; FRACTIONAL="fractional"

@dataclass(frozen=True)
class AccountSnapshot: account_id: str; mode: Mode; cash: float; nav: float; buying_power: float; as_of: datetime

@dataclass(frozen=True)
class BrokerOrder:
    client_order_id: str; broker_order_id: str | None; symbol: str; signed_qty: int
    order_type: str; limit_price: float | None; tif: str
    state: OrderState; filled_qty: int; avg_price: float | None; updated: datetime

class Broker(Protocol):
    mode: Mode
    def connect(self) -> None; def disconnect(self) -> None; def is_connected(self) -> bool
    def capabilities(self) -> frozenset[Capability]
    def assert_mode(self, expected: Mode, account_id: str | None = None) -> None   # raises IdentityMismatch
    def account(self) -> AccountSnapshot
    def positions(self) -> dict[str, int]          # raises StaleSnapshot after any adapter error until resnapshot
    def open_orders(self) -> list[BrokerOrder]
    def get_order(self, client_order_id: str) -> BrokerOrder | None
    def submit(self, order: Order) -> BrokerOrder  # result validated: coid/symbol/qty/type must echo the request
    def cancel(self, client_order_id: str) -> bool
    def fills(self, since: datetime) -> list[Fill]
```
* `submit` must be idempotent on `client_order_id`.
* A result that does not echo the request raises `BrokerContractError`, and the runner trips `KillLevel.CANCEL_ORDERS`.
* An order type outside `capabilities()` is rejected *before* any side effect.
* Our 20-hex `client_order_id` fits Alpaca's 48-character rule and IB's `orderRef`.

**Decorator chain** (StockSharp pattern): `JournalingBroker(RiskCheckedBroker(Venue))`. Each layer implements `Broker`; the runner only ever sees the outer layer.

**Implementations:**
- `PaperBroker`: fills at the next session open from the Panel, with `CostModel` and the participation cap from §08.6, so fills are no longer instant.
- `ShadowBroker`: identical fill model, virtual book only.
- `FaultyVenue(inner, script)`: test-only; injects rejects, partial fills, latency, disconnects and unknown outcomes.
- IB and Alpaca: extension adapters, specified by the contract tests only.

* **AC-08.2.1** Contract suite `tests/contracts/test_broker_contract.py`, parametrised over every adapter:
  - resubmitting the same coid returns the same order;
  - `get_order` finds a coid after reconnect;
  - `assert_mode(LIVE)` fails on Paper or Shadow;
  - `positions()` raises after a simulated disconnect until reconnect;
  - an unsupported capability is rejected with no side effect.
* **AC-08.2.2** `FaultyVenue` scenarios (timeout after the venue accepted the order; partial fill then cancel; fill arriving before the ack) all end with journal, OMS state and broker state agreeing.

## 08.3 Fill-aware reconciliation (`execution/reconcile.py`) — fixes D4
```python
@dataclass
class ReconReport:
    clean: bool
    position_breaks: list[tuple[str, int, int]]      # (symbol, expected, broker)
    unknown_orders: list[BrokerOrder]                # at broker, not in journal
    missing_orders: list[str]                        # journaled open, not at broker
    unexplained_fills: list[Fill]                    # fills with no journaled coid ("override")
    ca_suspected: list[str]                          # breaks coinciding with an adj_factor change

def expected_positions(snapshot: dict[str, int], fills: Iterable[Fill], ca_ratios: dict[str, float] = {}) -> dict[str, int]
def reconcile_book(snapshot, journal_fills, broker_positions, broker_open_orders, journal_open_coids, tol=0) -> ReconReport
```
Each run:
1. Pull `fills(since=last run_completed.ts)` and journal each fill.
2. Classify each fill as matched or override.
3. Check `expected_positions(snapshot, fills) == broker.positions()`.
4. Check that the broker's open orders equal the journal's open coids.
5. On any break other than `ca_suspected`: journal `recon_break` and halt.

* **AC-08.3.1** Overnight-fill scenario (submit after close t, fill at open t+1, run at close t+1) is clean. A regression test also demonstrates that the old naive check would have halted on it.
* **AC-08.3.2** A manual trade at the broker shows up as `unexplained_fills` plus a position break, and the run halts.
* **AC-08.3.3** A partial fill with its residual still working is clean, and the residual is reported.
* **AC-08.3.4** A 2:1 split day with no fills is flagged `ca_suspected` rather than treated as a break.

## 08.4 Execution modes, approvals and promotion (`live/governance.py`)
```python
@dataclass(frozen=True)
class Approval:
    strategy: str; version: str; config_hash: str; ledger_trial_id: str; lock_id: str   # SPEC-11 §11.6
    stage: Mode; approved_by: str; approved_at: datetime; expires_at: datetime
    caps: RiskLimits                 # stage-specific, e.g. LIVE gross <= 25% for the first 60 sessions
    monitoring_report_sha256: str    # renewal must attach the latest report
```
Approvals live in an append-only file managed by `AtomicJSON` and the journal.

Preflight adds `approval_valid`. It passes only if all of the following hold:
- the config hash matches the approval;
- `now < expires_at`;
- `broker.assert_mode(approval.stage)` succeeds;
- the research lock for the strategy is in state `HOLDOUT_PASSED` (SPEC-11).

**Promotion ladder (machine-checked inputs):**
- SHADOW → PAPER: at least 60 sessions; realization ratio of at least 0.5; zero technical incidents; parity replay clean (§08.7).
- PAPER → LIVE: at least 60 sessions; implementation shortfall at most 1.5× the cost model (§08.8); zero reconciliation breaks.
- LIVE scale-up: 25% → 50% → 100%, each step a new approval.

**HALT sentinel** (Vibe-Trading): if `<state_dir>/HALT` exists, the runner exits before preflight. It sits beside the kill-switch latch and works when every other component is broken.

* **AC-08.4.1** An expired approval fails preflight, so no orders are sent.
* **AC-08.4.2** A changed config hash without a new approval fails.
* **AC-08.4.3** A PAPER approval against a broker reporting LIVE fails.
* **AC-08.4.4** If the HALT file exists, the run exits with zero broker calls.

## 08.5 Pending-order reservations and event-driven risk rules (`execution/pretrade.py`, `risk/rules.py`)
* `check_orders(..., open_orders: list[BrokerOrder] = ())`: each working order's remaining quantity is valued at `max(limit_price, last_close, ref_price)` and **reserved** against per-name and basket limits.
* Rules evaluated after fill ingestion and before decisions:
```python
class RiskRule(Protocol):
    name: str
    action: KillLevel                                # PAUSE_SIGNALS | CANCEL_ORDERS | FLATTEN
    dry_run: bool                                    # evaluate and log only, during calibration
    def evaluate(self, ctx: RiskContext) -> RuleBreach | None
# built-ins: DailyLossRule(-3%), DrawdownLadderRule (SPEC-05 §05.8), RejectStreakRule(k=3),
#            SlippageRule(z>3 over n=10 fills), ContractViolationRule, StaleDataRule, ReconBreakRule
```
A breach trips the latched `KillSwitch` at the rule's `action` and is journaled. Each rule documents its false-positive budget, measured on backtest episodes.
* **AC-08.5.1** A working 4% buy plus a new 2% buy against a 5% per-name cap: the new order is rejected.
* **AC-08.5.2** Three consecutive broker rejects trip CANCEL_ORDERS.
* **AC-08.5.3** Realised slippage 3σ above the model over 10 fills trips PAUSE_SIGNALS.
* **AC-08.5.4** All SPEC-06 AC-06.5.x tests still pass.

## 08.6 Participation cap in backtester and paper/shadow venues (`backtest/engine.py`, `costs/models.py`) — fixes D5
New `BacktestConfig` fields:
- `max_participation: float | None = 0.10`: share of trailing (≤ t) ADV in shares that can fill;
- `residual_policy: Literal["carry", "drop"] = "carry"`;
- `min_commission: float = 0.0`.

```python
def clip_to_participation(delta: np.ndarray, adv_shares: np.ndarray, cap: float) -> tuple[np.ndarray, np.ndarray]  # (filled, residual)
```
Order of operations per symbol: clip to participation, then the cash/margin check, then lot rounding (qlib ordering).
- `carry`: the residual is kept as a pending target until a new target row arrives. New targets always override a residual.
- `drop`: the residual is logged to `missed`.

`BacktestResult` gains `unfilled` (date × symbol) and `participation` (filled / ADV).
* **AC-08.6.1** An order of 3× ADV with cap 0.1 fills over at least 30 sessions under carry, and fills only on day 1 under drop, with the rest recorded in `missed`.
* **AC-08.6.2** `max_participation=None` reproduces current results exactly.
* **AC-08.6.3 (revised after implementation).** Without a cap, Sharpe is non-increasing in AUM. With a cap, the implementation gap is non-decreasing in AUM: unfilled notional divided by NAV, mean over days.
  *Finding:* with the cap on, realised Sharpe can *rise* with AUM. The cap forces slow execution, which costs almost nothing for a persistent signal and avoids impact: synthetic momentum went from 0.57 at $1M to 0.67 at $10B. So realised Sharpe is not a capacity measure once fills are capped; capacity reports must show the implementation gap. The effect is recorded as a research lead for SPEC-12 §12.7 (no-trade bands / partial rebalancing).
* **AC-08.6.4** ADV uses only data ≤ t (extends the AC-06.1.2 oracle).

## 08.7 Backtest ⇄ live parity replay (`live/replay.py`, CLI `quantfund replay`)
```python
def replay_live(cfg: FundConfig, panel: Panel, start, end, broker_factory=ShadowBroker) -> ReplayResult
def parity_report(replay: ReplayResult, bt: BacktestResult) -> dict   # max|Δw|, order diffs, return corr, ΣΔPnL bps
```
`replay_live` runs `run_daily` once per session with `Panel.as_of(close + 2h)` and a `ShadowBroker`. Features are cached by the `as_of` content hash to keep CI fast.
* **AC-08.7.1** Over 500 synthetic sessions:
  - target rows are identical (|Δw| < 1e-9);
  - order sets differ by at most 1 share per name;
  - daily return correlation is above 0.999;
  - the cumulative difference is under 5 bps.

  Runs in CI.

## 08.8 Transaction-cost analysis (`execution/tca.py`)
Per fill:
- implementation shortfall vs decision price: `side·(P_fill − close_t)/close_t`;
- split into an **overnight gap** (`open_{t+1} − close_t`, which is alpha decay, not cost) and **execution cost** (`P_fill − open_{t+1}`).

Rolling estimate of the impact coefficient: η̂ from a regression of execution cost on `σ·sqrt(Q/ADV)`.

Report:
- p50 and p90 cost in bps;
- realised / model cost ratio;
- recommendation `recalibrate` when the ratio has been outside [0.67, 1.5] for 20 or more fills.
* **AC-08.8.1** On synthetic fills generated with a known η, η̂ is within 20% after 500 fills.
* **AC-08.8.2** The gap and execution cost sum to the total shortfall exactly.

## 08.9 Order state addition
`OrderState.SUBMIT_UNKNOWN` covers a submit that timed out or errored with an unknown outcome.

Legal transitions out of it: SUBMITTED, ACKNOWLEDGED, FILLED, REJECTED or ABANDONED, and **only** after `get_order` resolves it. Resubmitting is impossible while any coid is in `SUBMIT_UNKNOWN` (enforced in the OMS).
* **AC-08.9.1** A timeout in `FaultyVenue` after the venue accepted the order: the next run resolves it to SUBMITTED via `get_order` and sends nothing new.

## 08.10 Paper-qualification gate (executable checklist before LIVE)
`quantfund qualify --config …` must pass all of the following:
- the contract suite against the target adapter;
- the 20-scenario `FaultyVenue` drill;
- kill-switch drills: each level is tripped and then reset;
- a HALT drill;
- a crash-point recovery drill;
- 60 paper sessions with zero reconciliation breaks.

The output is a signed report (sha256) attached to the LIVE approval.
