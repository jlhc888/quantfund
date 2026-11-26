# quantfund

A spec-driven quantitative hedge fund system in Python (managed with `uv`), built from a synthesis of seven
books: Jansen *ML for Trading* 3e, Bernut *Algorithmic Short Selling* 2e, *Hands-On Financial Trading with
Python* 2e, Strimpel *Python for Algorithmic Trading Cookbook* 2e, *Developing HFT Systems*, *Options
Pricing with Python*, and *Building AI Agents for Finance*.

```
data (PIT, validated) → features (causal) → signals → target weights → risk overlays → backtest / live
                                                       ↑ the one contract between research and trading
```

## Read the design first (top-down)

| doc | what it answers |
|---|---|
| [docs/01_first_principles.md](docs/01_first_principles.md) | Why the system is shaped this way — the 12 laws derived from first principles |
| [docs/02_architecture.md](docs/02_architecture.md) | Layers, the four data contracts, research & production data flow, ADRs |
| [docs/03_research_synthesis.md](docs/03_research_synthesis.md) | What came from which book; how conflicts between books were resolved |
| [docs/04_validation_protocol.md](docs/04_validation_protocol.md) | Gates G0–G5 a strategy must pass before capital |
| [docs/05_operations.md](docs/05_operations.md) | Runbook: schedule, kill switch, incidents, going live with a real broker |
| [docs/06_repo_survey.md](docs/06_repo_survey.md) | Survey of 67 forked quant/finance repos: verdicts, best ideas, red flags |
| [docs/07_improvement_plan.md](docs/07_improvement_plan.md) | What to improve from the survey, why (first principles), defects found, phased roadmap |
| [docs/specs/](docs/specs/) | SPEC-01…07 (v1, implemented) and SPEC-08…14 (v2, specified, not yet built) |
| [docs/research/repos/](docs/research/repos/) | Six full repo-group reviews (~48k words) |
| [docs/research/digests/](docs/research/digests/) | ~50k words of per-book digests the design was built from |

Every acceptance criterion `AC-xx.y.z` in the specs has a matching test in `tests/test_specXX_*.py`.

## Quick start

```bash
uv sync
```

```bash
uv run pytest
```

```bash
uv run quantfund research --config configs/momentum.yaml
```

```bash
uv run quantfund backtest --config configs/momentum.yaml --family xs_equity
```

```bash
uv run quantfund run-daily --config configs/momentum.yaml --dry-run
```

```bash
uv run quantfund options --S 100 --K 105 --T 1 --r 0.05 --sigma 0.2 --q 0.01
```

Data defaults to a deterministic synthetic regime-switching market with a small *planted* signal, so the whole
system runs offline and tests are reproducible. Point `data.source` at `csv` or `yfinance`
(`uv sync --extra data`) for real data. LightGBM is optional (`uv sync --extra ml`; needs `brew install libomp`).

## Package map

| package | responsibility | spec |
|---|---|---|
| `data` | Panel contract, PIT `as_of`, validation (fail-closed), versioned Parquet+DuckDB store, universe, synthetic generator, adapters | 01 |
| `features`, `labels` | causal transforms, range vol estimators, momentum/reversal, Bernut regimes & relative series, fracdiff; forward/triple-barrier labels, uniqueness weights | 02 |
| `research` | IC/ICIR/decay/quantiles, purged walk-forward & k-fold, PSR/DSR/MinTRL/FDR/bootstrap, ledger (trial counting), forensics, tear sheet | 03 |
| `models`, `signals` | split-aware preprocessing, ridge baseline, GBM, walk-forward OOS predictions; strategy registry; LLM-agent signal gate | 04 |
| `portfolio`, `risk`, `costs` | allocators (EW, inv-vol, ERC, HRP, MVO-LW), constraints, sizing/Kelly, risk-appetite & vol-target overlays; VaR/CVaR, exposures, limits, latched kill switch, stress, PSI; sqrt-impact costs | 05 |
| `backtest`, `execution`, `live`, `monitoring` | event-driven next-open engine; orders, OMS state machine, basket pre-trade checks, paper broker, FIFO journal, reconciliation; daily runner with preflight; tiered alerts | 06 |
| `options` | BSM + all Greeks, IV solver, CRR trees, Monte Carlo (antithetic/control variate, barriers, Asians), option book | 07 |

## Things found while building (worth knowing)

* The *Options Pricing* book's ch4 test vector violates put-call parity, and its ch8 charm/color values carry sign errors — verified by finite differences; see SPEC-07 errata.
* Measuring IC decay as `open[t+h]/open[t]` for a close-t score is a look-ahead (it includes the known open→close move of day t). Fixed and regression-tested.
* Net/gross limits must be checked on the whole post-trade basket, not order by order — otherwise a dollar-neutral rebalance from flat is rejected leg by leg.
