# SPEC-16 — Dashboard and control panel

> **Status:** implemented (`dashboard/data.py`, `dashboard/controls.py`, `dashboard/app.py`, CLI
> `quantfund dashboard`). Optional dependency group `dashboard` (Streamlit, Plotly).

**Motivation:** the system already computes everything an operator needs: backtests, ledger, lifecycle, journals,
kill switch, approvals and the brief. But each of these is behind a separate CLI command, and charts exist only as
Markdown tear sheets. A dashboard puts them on one screen. A control panel makes the few safe interventions possible
without a terminal.

## First principles
1. **Views are derived, never stored.** Every number on screen is recomputed from a source of truth: ledger,
   journals, latched files or a backtest of the config. The dashboard has no cache that could drift from reality,
   except Streamlit's in-process memo, which is keyed on file mtimes and config hashes.
2. **Reading never writes.** Building any view leaves every byte under `state/`, `research/` and `reports/`
   unchanged. AC-16.1.1 tests this. Read-only journal access skips `Journal.__init__`, because that call creates
   directories.
3. **Evidence is labelled with its kind.** A backtest marks the development window and the holdout boundary
   (`research.dev_end`). Research sweeps show in-sample ledger metrics together with the trial count, and the
   deflated Sharpe ratio when a family has two or more trials. A backtest curve is never shown as a track record.
4. **The panel tightens freely; loosening is deliberate; trading stays in the CLI.**
   | class | actions | requirement |
   |---|---|---|
   | tighten | trip kill switch, write `HALT`, revoke approval | operator + reason |
   | loosen | reset kill switch, remove `HALT` | operator + reason + the strategy name typed back |
   | preview | dry-run of the daily run (no lock, no journal) | none |
   | CLI only | grant an approval, a real `run-daily`, `lock`, `holdout` | (refused by the panel) |

   Granting an approval needs a qualification-report hash for LIVE (SPEC-08 §08.4). A real run needs the writer
   lock. Neither belongs behind a button.
5. **Every control action is audited in a hash-chained journal** (`<state_dir>/control_audit.jsonl`), including
   refused ones. The audit is written before the action, then the outcome is appended.
6. **Preferences can never hide an ACT item.** Brief-topic preferences (daily / weekly / off per area) only filter
   INFO and OK. WATCH items can be demoted to weekly but not hidden.
7. **Local only.** The server binds to 127.0.0.1. There is no authentication layer, so the dashboard is never
   exposed on a network interface.

## 16.1 Data layer (`dashboard/data.py`, no Streamlit import)
```python
discover_configs(root="configs") -> dict[str, Path]          # YAMLs with a `strategy` key
load_strategy(path) -> StrategyView                          # panel, backtest, weights, scores, benchmark
window(series, "1M|3M|6M|YTD|1Y|2Y|All") -> series
kpis(r, bench) -> {total_return, cagr, max_drawdown, sharpe, vol, ...} for strategy and benchmark
drawdown(r); monthly_table(r) -> year × (Jan..Dec, Year); trailing_returns(r, bench) -> MTD/3M/6M/YTD/1Y + gap
rolling_vol(r, 63); risk_score(r, bench) -> 0..100 + components
rank_heatmap(scores, top=10); rank_movers(scores, n=10)
day_contributions(view, day) -> per-asset prev-close weight × return, contribution; gross estimate vs net
sector_exposure(view) -> latest long / short / net weight by point-in-time sector
ledger_frame(path) -> one row per trial (metrics, params, decision, evidence); family_summary(...)
parameter_response(df, param, metric) -> points, binned median, Spearman ρ
account_summary(cfg) -> NAV history, positions, working orders, kill switch, approval, HALT, last decision
```
`risk_score` is the mean of three empirical percentiles, each taken within the strategy's own history: current
drawdown depth, 63-session vol relative to its full-history median, and 63-session underperformance against the
benchmark. 0 means less adverse pressure and 100 means more. It is a ranking of today against the strategy's past,
not a probability.

## 16.2 Controls (`dashboard/controls.py`)
```python
class ControlRefused(Exception)
trip_kill(cfg, level, operator, reason); reset_kill(cfg, operator, reason, confirm)
set_halt(cfg, operator, reason); clear_halt(cfg, operator, reason, confirm)
revoke_approval(cfg, operator, reason)
dry_run_preview(cfg) -> dict                                  # run_daily(dry_run=True)
refuse(cfg, action, operator, why)                            # audited refusal for CLI-only actions
Preferences.load/save; filter_items(items, prefs, cadence)   # never hides ACT, never hides WATCH on daily
Notes: create / update / close / reopen / list (hash-chained journal state/dashboard/notes.jsonl)
```

## 16.3 App (`dashboard/app.py`)
Top navigation, with a sidebar for strategy selection and quick status:
- **Strategies:** KPI tiles vs the benchmark; growth / relative / drawdown chart with window buttons and the holdout
  marker; risk vs return; trailing returns; risk score gauge; 63-session vol; monthly calendar; a day review with
  per-asset contributions; leadership map and rank movers; sector exposure; the latest tear sheet.
- **Accounts:** one row per state directory (NAV, P&L, return, Sharpe, max DD, kill-switch level, approval stage),
  plus the selected account's equity, positions and recent decisions.
- **Research:** a sweep table per ledger family (best and median Sharpe, trials, effective K, window), the
  lifecycle state, parameter-response scatters with Spearman ρ, and trial equity curves.
- **Operations:** the brief (filtered by preferences); a control panel with tighten and loosen controls, dry-run
  preview and CLI-only notices; the control audit trail; brief-topic preferences.
- **Notes:** a notes library with labels, priority, open and closed status, an optional strategy and date anchor,
  and search. A note anchored to a date shows as a dot on the strategy calendar.

## Acceptance criteria
| id | criterion |
|---|---|
| AC-16.1.1 | building every view for every config (strategy, accounts, research, brief) leaves the sha256 of every file under the state, research and reports dirs unchanged, and creates no files |
| AC-16.1.2 | `monthly_table` compounds daily returns exactly; the Year column equals the compounded year; `trailing_returns` gap = strategy − benchmark |
| AC-16.1.3 | `window` slices are calendar-correct (YTD starts on the first session of the year) and `kpis` matches `backtest.metrics.performance` |
| AC-16.1.4 | `day_contributions` sums to the gross portfolio return of that day computed from the backtest's positions |
| AC-16.1.5 | `parameter_response` returns the Spearman ρ of scipy and a binned median that is monotone for a monotone synthetic response |
| AC-16.1.6 | `risk_score` ∈ [0, 100], and it rises when a drawdown is planted at the end of the series |
| AC-16.2.1 | tighten actions need operator and reason; loosen actions also need the confirmation; a refusal changes no latch and is audited |
| AC-16.2.2 | the audit journal validates (hash chain) and records actor, action, reason and outcome for every attempt |
| AC-16.2.3 | `filter_items` never removes ACT; WATCH survives the daily cadence; `off` hides only INFO and OK |
| AC-16.2.4 | the dry-run preview writes nothing (file hashes unchanged) |
| AC-16.2.5 | notes fold correctly through create → update → close → reopen; the journal validates |
| AC-16.3.1 | the app renders every page with no exception (Streamlit `AppTest`) |
| AC-16.3.2 | the CLI launches Streamlit bound to 127.0.0.1 |
