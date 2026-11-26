# SPEC-01 — Data layer (`quantfund.data`)

**Purpose.** Deliver point-in-time-correct, validated market data in contract C1 (see `02_architecture.md`). Principles D1–D4.

## 01.1 Panel
```python
class Panel:
    def __init__(self, df: pd.DataFrame)            # long format, contract C1
    @classmethod
    def from_wide(cls, fields: dict[str, pd.DataFrame], available_lag: pd.Timedelta) -> Panel
    def field(self, name: str, adjusted: bool = False) -> pd.DataFrame   # wide date×symbol
    def as_of(self, t: pd.Timestamp) -> Panel        # rows with available_at <= t only
    def dates: pd.DatetimeIndex ; symbols: list[str]
```
* `field("close", adjusted=True)` returns `close * adj_factor` (same for open/high/low); `adj_close` ≡ adjusted close.
* **AC-01.1.1** Construction rejects duplicate `(date, symbol)` and missing required columns.
* **AC-01.1.2** `as_of(t)` never returns a row whose `available_at > t`.
* **AC-01.1.3** Wide views are sorted by date, columns sorted by symbol.

## 01.2 Validation (`validate.validate_panel(panel) -> QualityReport`)
Checks (each produces a named `Issue(severity ∈ {ERROR, WARN}, check, symbol, date, detail)`):

| check | rule | severity |
|---|---|---|
| `nonpositive_price` | any O/H/L/C ≤ 0 | ERROR |
| `ohlc_inconsistent` | `high < max(open, close)` or `low > min(open, close)` | ERROR |
| `negative_volume` | volume < 0 | ERROR |
| `zero_lag` | `available_at` ≤ session open of `date` (bar known before it happened) | ERROR |
| `stale_price` | close unchanged for ≥ `stale_days` (default 5) consecutive sessions with volume > 0 | WARN |
| `return_outlier` | \|log return\| > `max_abs_logret` (default 0.5) on *adjusted* close | WARN |
| `split_suspect` | raw close jump with \|ratio − k\| or \|1/ratio − k\| < 0.02 for k∈{2,3,4,5,10} and adjusted return ≈ 0 not true | WARN |
| `missing_bars` | symbol missing on a calendar day between its first and last date | WARN |
| `repeated_bar` | O/H/L/C **and** volume identical to the previous session (stuck feed) — SPEC-09 | ERROR |
| `unit_scale` | raw close ≈ 100× or 1000× (or 1/k) its trailing median with no corporate action — SPEC-09 | ERROR |
| `survivorship`, `ticker_reuse` | with a security master: listed names missing / one symbol spanning two entities — SPEC-09 | ERROR |

* `QualityReport.ok` ⇔ no ERROR. `fail_closed(report)` raises `DataQualityError` when not ok.
* **AC-01.2.1** Each check fires on a constructed bad example and not on clean synthetic data.

## 01.3 Store (`store.ParquetStore`)
* `write(name, df, meta)` writes `root/name/v=<n>/data.parquet` + `meta.json` (source, created_at, row count, content sha256). Never overwrites: new version each write.
* `read(name, version=None)` latest by default. `versions(name)`.
* `query(sql)` runs DuckDB over the Parquet tree (view per dataset).
* **AC-01.3.1** Round-trip equality; second write creates v=2; hash recorded matches content.

## 01.4 Universe (`universe.liquid_universe`)
`eligible[t, s] = (history_days ≥ min_history) & (median_{63}(close·volume) ≥ min_adv) & (close ≥ min_price)` computed with data ≤ t only (rolling, shifted to use info known at close t).
* **AC-01.4.1** A symbol that only becomes liquid later is ineligible before that date (no look-ahead).

## 01.5 Synthetic generator (`synthetic.generate_panel`)
Regime-switching multi-asset generator for tests and demos (ML4T ch5 stylised facts; Bernut ch9 "model returns, not prices"):
* Market factor with 2-state Markov regime (calm/stress: vol 12%/35% annualised, drift +8%/−20%, transition p_stay 0.99/0.97).
* Per-asset return `r_i = β_i·f + ε_i`, β ~ U(0.5,1.5), idiosyncratic GARCH(1,1) vol (ω set for target vol, α=0.08, β=0.90), Student-t(5) shocks scaled to unit variance.
* Optional **planted signal**: a persistent latent `alpha_i,t` (AR(1), φ=0.98) adds `κ·alpha_i,t-1` to next-day returns and is observable only through *past* returns (momentum-like), so a correct causal strategy can find it and a look-ahead bug inflates it.
* OHLC from close with intraday range ∝ daily vol; volume lognormal ∝ price⁻¹; random splits with `adj_factor`; random delistings (symbol stops trading) to test survivorship handling.
* `available_at = date + 16:15 America/New_York` converted to UTC.
* Deterministic given `seed`.
* **AC-01.5.1** Same seed ⇒ identical panel. **AC-01.5.2** Passes `validate_panel` with no ERROR. **AC-01.5.3** Absolute returns show volatility clustering: ACF of r² at lag 1 > 0.05.

## 01.6 Adapters (`data.adapters`)
`DataAdapter` protocol: `fetch(symbols, start, end) -> Panel`. Implementations: `CSVAdapter` (one file per symbol with columns date,open,high,low,close,adj_close,volume), `YFinanceAdapter` (optional extra `data`; computes `adj_factor = adj_close/close`; `available_at` = close + 15 min).
