"""Command-line interface: ``uv run quantfund --help``."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from quantfund.core.config import FundConfig

app = typer.Typer(add_completion=False, help="Spec-driven quant hedge fund system. See docs/.")
con = Console()


def _cfg(path: str | None) -> FundConfig:
    return FundConfig.load(path) if path else FundConfig()


@app.command()
def data(config: str = typer.Option(None, help="YAML config"), store: str = "data_store"):
    """Load data, validate (fail-closed report), and write a versioned snapshot."""
    from quantfund.data import validate_panel
    from quantfund.data.store import ParquetStore
    from quantfund.pipeline import load_panel

    cfg = _cfg(config)
    panel = load_panel(cfg)
    rep = validate_panel(panel)
    con.print(f"{panel}\nvalidation: {'OK' if rep.ok else 'ERRORS'} — {rep.summary()}")
    v = ParquetStore(store).write("prices", panel.frame, {"source": cfg.data.source})
    con.print(f"stored prices v={v} in {store}/")


@app.command()
def research(config: str = typer.Option(None), horizon: int = 21,
             strategies: str = "momentum_12_1,low_vol,short_reversal,regime_relative"):
    """Univariate signal triage (gate G1): IC, ICIR, HAC t, sign consistency, decay, BH-FDR."""
    import numpy as np
    from scipy import stats

    from quantfund.labels import forward_open_returns
    from quantfund.pipeline import load_panel
    from quantfund.research import ic as icm
    from quantfund.research.cv import PurgedWalkForward, WalkForwardConfig
    from quantfund.research.stats import benjamini_hochberg
    from quantfund.signals import get_strategy

    cfg = _cfg(config)
    panel = load_panel(cfg)
    fwd = forward_open_returns(panel.field("open", adjusted=True), horizon)
    cv = PurgedWalkForward(WalkForwardConfig(train_min=252, test_size=252, label_horizon=horizon))
    rows, pvals = [], []
    for name in strategies.split(","):
        s = get_strategy(name)(panel, {"benchmark": cfg.data.benchmark})
        ic = icm.ic_series(s, fwd)
        summ = icm.ic_summary(ic, horizon)
        folds = [te for _, te in cv.split(len(ic))]
        fs = icm.fold_ic_stats(ic, folds)
        dec = icm.ic_decay(s, panel.field("open", adjusted=True), (1, 5, 21, 63))
        p = 2 * (1 - stats.norm.cdf(abs(summ["t_hac"]))) if np.isfinite(summ["t_hac"]) else 1.0
        pvals.append(p)
        rows.append((name, summ, fs["sign_consistency"], dec, p))
    rej = benjamini_hochberg(pvals, 0.10)
    t = Table(title=f"Signal triage (h={horizon} sessions, next-open convention)")
    for c in ["strategy", "mean IC", "ICIR", "t(HAC)", "sign cons.", "IC@1/5/21/63", "BH q=.10"]:
        t.add_column(c)
    for (name, s, sc, dec, p), r in zip(rows, rej):
        t.add_row(name, f"{s['mean']:.4f}", f"{s['icir']:.3f}", f"{s['t_hac']:.2f}", f"{sc:.0%}",
                  " / ".join(f"{x:.3f}" for x in dec.values), "PASS" if r and s["mean"] > 0 else "fail")
    con.print(t)


@app.command()
def backtest(config: str = typer.Option(None), out: str = "reports", family: str = typer.Option(None),
             hypothesis: str = "", no_overlay: bool = False):
    """Backtest with costs, cost-sensitivity grid, tear sheet, and a ledger record (counts toward DSR)."""
    from quantfund.core.hashing import frame_hash
    from quantfund.data.store import ParquetStore  # noqa: F401
    from quantfund.pipeline import backtest as bt
    from quantfund.pipeline import compute_targets, load_panel
    from quantfund.research.ledger import Ledger, Trial
    from quantfund.research.report import tearsheet

    cfg = _cfg(config)
    panel = load_panel(cfg)
    targets = compute_targets(panel, cfg)
    res = bt(panel, cfg, targets, use_overlay=not no_overlay)
    grid = {k: bt(panel, cfg, targets, cost_multiplier=k, use_overlay=not no_overlay).returns for k in (0.0, 2.0, 3.0)}
    grid[1.0] = res.returns
    grid = dict(sorted(grid.items()))
    ledger = Ledger(cfg.ledger_path)
    fam = family or cfg.strategy
    bench = panel.field("close", adjusted=True)[cfg.data.benchmark] if cfg.data.benchmark in panel.symbols else None
    n = ledger.n_trials(fam) + 1
    text = tearsheet(res, bench, grid, n_trials=n, title=f"{cfg.name}: {cfg.strategy}")
    Path(out).mkdir(parents=True, exist_ok=True)
    path = Path(out) / f"{cfg.strategy}_tearsheet.md"
    path.write_text(text)
    m = res.summary()
    ledger.record(Trial(family=fam, hypothesis=hypothesis or f"{cfg.strategy} default", config=cfg.model_dump(),
                        metrics={k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "annual_turnover")},
                        data_hash=frame_hash(panel.frame[["date", "symbol", "close"]])))
    con.print(text)
    con.print(f"\n[bold]tear sheet:[/bold] {path}  ·  ledger trials in family '{fam}': {n}")


@app.command("run-daily")
def run_daily_cmd(config: str = typer.Option(None), as_of: str = typer.Option(None, help="YYYY-MM-DD; default last bar"),
                  dry_run: bool = False, force: bool = False):
    """Post-close production run (paper broker). Idempotent, calendar-gated, fail-closed preflight."""
    from quantfund.execution.broker import PaperBroker
    from quantfund.live import run_daily
    from quantfund.pipeline import cost_model, load_panel

    cfg = _cfg(config)
    panel = load_panel(cfg)
    broker = PaperBroker(cfg.initial_capital, cost_model(cfg), state_path=Path(cfg.state_dir) / "paper_broker.json",
                         fill_mode="next_open")
    d = as_of or str(panel.dates[-1].date())
    import pandas as pd

    day = pd.Timestamp(d)
    if broker.open_orders() and not dry_run and day in panel.dates:
        # paper venue: yesterday's market-on-open orders fill at today's open, before today's run
        filled = broker.settle(panel.field("open").loc[day].dropna().to_dict(), ts=f"{d}T14:30:00+00:00")
        con.print(f"settled {len(filled)} working orders at the {d} open")
    out = run_daily(cfg, panel, broker, d, dry_run=dry_run, force=force)
    con.print(f"[bold]{out.status}[/bold] {out.as_of}")
    if out.detail and not dry_run:
        con.print({k: v for k, v in out.detail.items() if k in ("status", "nav", "n_orders", "n_accepted", "rejected")})


@app.command()
def kill(level: str = typer.Option(..., help="PAUSE_SIGNALS|CANCEL_ORDERS|FLATTEN|SHUTDOWN"),
         reason: str = typer.Option(...), config: str = typer.Option(None)):
    """Trip the latched kill switch."""
    from quantfund.risk.killswitch import KillLevel, KillSwitch

    cfg = _cfg(config)
    ks = KillSwitch(Path(cfg.state_dir) / "killswitch.json")
    ks.trip(KillLevel[level], reason, by="cli")
    con.print(ks.status())


@app.command("kill-reset")
def kill_reset(operator: str = typer.Option(...), reason: str = typer.Option(...), config: str = typer.Option(None)):
    """Reset the kill switch (audited)."""
    from quantfund.risk.killswitch import KillSwitch

    cfg = _cfg(config)
    ks = KillSwitch(Path(cfg.state_dir) / "killswitch.json")
    ks.reset(operator, reason)
    con.print(ks.status())


@app.command()
def status(config: str = typer.Option(None)):
    """Kill-switch state, last decision, positions."""
    import json

    from quantfund.live import StateStore

    cfg = _cfg(config)
    st = StateStore(cfg.state_dir)
    con.print({"kill_switch": st.killswitch.status(), "positions": st.last_positions()})
    if st.decisions.exists():
        last = st.decisions.read_text().strip().splitlines()[-1]
        d = json.loads(last)
        con.print({k: d.get(k) for k in ("as_of", "status", "nav", "n_orders", "n_accepted", "config_hash")})


@app.command()
def options(S: float = 100, K: float = 105, T: float = 1.0, r: float = 0.05, sigma: float = 0.2, q: float = 0.01):
    """Price a vanilla option with BSM, CRR and MC, and print Greeks."""
    from quantfund.options import bsm, montecarlo, trees

    t = Table(title=f"S={S} K={K} T={T} r={r} σ={sigma} q={q}")
    for c in ["", "call", "put"]:
        t.add_column(c)
    t.add_row("BSM", f"{bsm.price(S, K, T, r, sigma, q, 'call'):.4f}", f"{bsm.price(S, K, T, r, sigma, q, 'put'):.4f}")
    t.add_row("CRR European", f"{trees.crr_price(S, K, T, r, sigma, q, 'call', steps=1000):.4f}",
              f"{trees.crr_price(S, K, T, r, sigma, q, 'put', steps=1000):.4f}")
    t.add_row("CRR American", f"{trees.crr_price(S, K, T, r, sigma, q, 'call', True, 1000):.4f}",
              f"{trees.crr_price(S, K, T, r, sigma, q, 'put', True, 1000):.4f}")
    mc_c, se_c = montecarlo.european_mc(S, K, T, r, sigma, q, "call")
    mc_p, se_p = montecarlo.european_mc(S, K, T, r, sigma, q, "put")
    t.add_row("MC (antithetic)", f"{mc_c:.4f} ± {se_c:.4f}", f"{mc_p:.4f} ± {se_p:.4f}")
    for g in ["delta", "gamma", "vega_per_point", "theta_per_day", "rho_per_pct"]:
        c, p = bsm.scaled_greeks(S, K, T, r, sigma, q, "call"), bsm.scaled_greeks(S, K, T, r, sigma, q, "put")
        t.add_row(g, f"{c[g]:.6f}", f"{p[g]:.6f}")
    con.print(t)


if __name__ == "__main__":
    app()
