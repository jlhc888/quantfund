# SPEC-06 — Backtest engine, execution, live operations

> **Partly superseded by [SPEC-08](SPEC-08-execution-reliability.md):** §06.5 (reservations), §06.6 (Broker v2), §06.7 (fill-aware reconciliation), §06.8 (journal-first runner) — fixes defects D2–D5 in `07_improvement_plan.md`. §06.1 gains a participation cap (SPEC-08 §08.6).

## 06.1 Backtest engine (`backtest.engine.run_backtest`) — ML4T ch16, Hands-On ch8, Bernut ch6 (fixed)
```python
def run_backtest(panel: Panel, targets: pd.DataFrame, config: BacktestConfig,
                 overlay: Callable[[pd.Series_equity_so_far], float] | None = None) -> BacktestResult
```
**Timeline semantics (non-negotiable):**
1. `targets.loc[t]` is decided with information up to close *t*.
2. Orders are filled at **open of t+1** (raw open × adj factor consistency handled by using adjusted prices for valuation and raw prices for share counts) with costs from `CostModel` using trailing (≤ t) ADV and σ.
3. Day t+1 P&L = holdings after the open fill × (close_{t+1} − open_{t+1}) + overnight P&L of holdings *before* the fill × (open_{t+1} − close_t). I.e. returns are earned only by positions actually held over each interval.
4. Shares are integers rounded toward zero (`fractional=False` default) unless `fractional=True`.
5. Cash accrues `cash_rate` daily (default 0). Shorts: proceeds credited, `borrow_bps_annual` (default 25) charged on short notional daily.
6. Sells processed before buys; if cash would go below `-max_margin·NAV`, buys are scaled down.
7. A symbol with no price on t+1 (halt/delist): order is skipped (logged as `missed`); a delisted holding is liquidated at its last close with `delist_haircut` (default 0%).
8. `overlay(equity_history)` → gross multiplier applied to the target row before trading (used for `risk_appetite` / vol-target, path-dependent).
9. Targets between rebalance dates are NaN rows ⇒ no trade (positions drift).

`BacktestResult`: `equity`, `returns` (net), `gross_returns`, `costs`, `turnover` (½Σ|Δw| per day), `positions` (shares), `weights` (end of day), `trades` (DataFrame: date, symbol, qty, price, cost), `missed`.
* **AC-06.1.1** Zero targets ⇒ equity constant (cash_rate 0).
* **AC-06.1.2 (no look-ahead)** If targets on day t are set to `sign(return of t+1)` (an oracle), the engine still realises the oracle only from t+1's open→close and later; with targets equal to `sign(return of t)` (information at t) the engine never earns day-t's return.
* **AC-06.1.3** 100% in one asset with zero cost reproduces open-to-open asset return from the first fill.
* **AC-06.1.4** Costs > 0 ⇒ net equity < gross equity; doubling cost multiplier increases total cost.
* **AC-06.1.5** Accounting identity: `equity = cash + Σ shares·close` every day.

## 06.2 Metrics (`backtest.metrics.performance`)
CAGR (`(E_T/E_0)^(252/n) − 1`), ann. vol, Sharpe (arithmetic, stated), Sortino (target 0), Calmar, MDD, max DD duration, Ulcer, UPI, hit rate, profit factor, payoff ratio, expectancy, tail ratio (p95/|p5|), common-sense ratio (profit factor × tail ratio), avg turnover, annual turnover, VaR95, CVaR95, skew, kurtosis, (with benchmark) beta, alpha, IR, tracking error.

## 06.3 Orders & OMS (`execution.oms`) — HFT ch2, ML4T ch25
States: `CREATED → SUBMITTED → ACKNOWLEDGED → PARTIALLY_FILLED → FILLED`; terminal also `CANCELED`, `REJECTED`, `EXPIRED`; `PENDING_CANCEL` between ACK/PARTIAL and CANCELED (a fill may still arrive → FILLED). Illegal transitions raise `InvalidTransition`. Fill before ACK is accepted (implies ACK). Tracks `filled_qty`, `avg_fill_price`, `remaining`.
* **AC-06.3.1** Every legal transition in the table succeeds; every other raises. **AC-06.3.2** Overfill raises.

## 06.4 Targets → orders (`execution.orders.targets_to_orders`) — Cookbook ch14 `order_target_percent`
`delta_shares = floor_toward_zero(target_w·NAV/price) − current_shares`, skip |delta·price| < `min_trade_notional`. `client_order_id = sha1(strategy|symbol|decision_date|version)[:20]`.

## 06.5 Pre-trade checks (`execution.pretrade.check_orders`) — SEC 15c3-5 style
Per-order rejects (with reason): restricted symbol, order notional > `max_order_notional_pct·NAV`, post-trade |w_name| > max_weight, price stale (> `max_price_age`), kill switch tripped (rejects all non-reducing orders; when FLATTEN only reducing orders allowed), duplicate client_order_id.
**Basket-level** (portfolio limits are properties of the whole post-trade basket, not of each order in sequence): if the basket's gross > max_gross or net outside the band, every non-reducing order is rejected with `basket_max_gross` / `basket_net_band`; risk-reducing orders still pass.
* **AC-06.5.1** Each rule rejects its violating order and passes a clean one. **AC-06.5.2** A dollar-neutral basket from flat passes even though its first legs alone breach the net band.

## 06.6 Broker (`execution.broker`)
`Broker` protocol: `positions() -> dict[str, int]`, `cash() -> float`, `submit(order) -> str`, `cancel(id)`, `open_orders()`, `fills(since)`. `PaperBroker(prices, cost_model)` fills market orders at next provided price with costs, idempotent on `client_order_id`. IB extension point documented (TWS/Gateway ports, clientId per process, nextValidId, reconnect + reconcile before resuming).

## 06.7 Reconciliation & journal (`execution.reconcile`, `execution.journal`) — Bernut ch10, ML4T ch25
* `reconcile(internal_positions, broker_positions, tol=0)` → list of breaks; any break ⇒ caller halts (P3).
* `classify(orders, fills)` → outer merge on `client_order_id`: `matched`, `missed` (order without fill), `override` (fill without order).
* `FifoLedger`: open/add/close lots FIFO, partial closes, reversals; realised P&L per lot; MAE/MFE per closed trade given price path.
* **AC-06.7.1** Buy 100 @10, buy 100 @12, sell 150 @14 ⇒ realised = 100·4 + 50·2 = 500, remaining lot 50 @12. **AC-06.7.2** Sell 250 from long 200 ⇒ short 50 opened.

## 06.8 Live runner (`live.runner.run_daily`) — Hands-On ch17–18, ML4T ch25
Steps exactly as `02_architecture.md §2.5`. State dir holds `decisions.jsonl`, `killswitch.json`, `positions.json`. Flags: `dry_run`, `force` (bypasses calendar/idempotency only, recorded). Never bypasses preflight or kill switch.
* `preflight(...)` → `PreflightReport(checks: list[(name, ok, detail)])`: data freshness (latest bar date == as-of session), data validation (no ERROR), broker reachable, positions reconcile with last persisted state, kill switch clear, config hash recorded. Any failure ⇒ no orders.
* **AC-06.8.1** Second run for the same date is a no-op. **AC-06.8.2** Tripped kill switch ⇒ no orders submitted, decision logged with reason. **AC-06.8.3** Dry run submits nothing and writes no decision record (prints only). **AC-06.8.4** A notification exception does not prevent the decision record.

## 06.9 Monitoring (`monitoring`) — ML4T ch26
`rolling_metrics(returns, windows=(21, 63, 126))`; `alert_level(live_returns, expected_sharpe)`: WATCH if 63d Sharpe < expected − 0.5, WARNING if < 0.5 for 2 consecutive checks, CRITICAL if 63d Sharpe < 0 and DD beyond historical max; `realization_ratio = live Sharpe / backtest Sharpe`.
