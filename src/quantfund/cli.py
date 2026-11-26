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


def _dev_view(cfg, panel):
    """Research sees the development window only (SPEC-11); the holdout stays untouched until the lock."""
    return panel.between(end=cfg.research.dev_end) if cfg.research.dev_end else panel


def _prereg(cfg):
    from quantfund.research.lifecycle import Prereg

    return Prereg.load(cfg.research.prereg) if cfg.research.prereg else None


@app.command()
def research(config: str = typer.Option(None), horizon: int = 21,
             strategies: str = "momentum_12_1,low_vol,short_reversal,regime_relative",
             n_controls: int = 30):
    """Signal triage (gate G1, SPEC-11 §11.2): IC vs a random-control null, naive vs HAC t, decay tripwires,
    uniqueness against the other candidates, BH-FDR."""
    import numpy as np
    from scipy import stats

    from quantfund.labels import forward_open_returns
    from quantfund.pipeline import load_panel
    from quantfund.research import ic as icm
    from quantfund.research.stats import benjamini_hochberg
    from quantfund.signals import get_strategy

    cfg = _cfg(config)
    panel = _dev_view(cfg, load_panel(cfg))
    opn = panel.field("open", adjusted=True)
    fwd = forward_open_returns(opn, horizon)
    names = strategies.split(",")
    scores = {n: get_strategy(n)(panel, {"benchmark": cfg.data.benchmark}) for n in names}
    rows, pvals = [], []
    for name, s in scores.items():
        summ = icm.ic_summary(icm.ic_series(s, fwd), horizon)
        tri = icm.ic_triage(s, fwd, horizon=horizon, n_controls=n_controls)
        dec = icm.ic_decay(s, opn, (1, 5, 21, 63))
        flags = icm.ic_tripwires(dec, summ["mean"])
        others = {k: v for k, v in scores.items() if k != name}
        uniq = float(icm.factor_uniqueness(s, others).max()) if others else 0.0
        pvals.append(2 * (1 - stats.norm.cdf(abs(summ["t_hac"]))) if np.isfinite(summ["t_hac"]) else 1.0)
        rows.append((name, summ, tri, dec, flags, uniq))
    rej = benjamini_hochberg(pvals, 0.10)
    t = Table(title=f"Signal triage (h={horizon}, next-open, dev window ≤ {cfg.research.dev_end or 'ALL'})")
    for c in ["strategy", "mean IC", "t naive/HAC", "null p95", "verdict", "max corr", "IC@1/5/21/63", "flags", "G1"]:
        t.add_column(c)
    for (name, s, tri, dec, flags, uniq), r in zip(rows, rej, strict=True):
        g1 = tri["verdict"] == "ALIVE" and bool(r) and uniq < 0.7 and not any(f.severity == "ERROR" for f in flags)
        t.add_row(name, f"{s['mean']:.4f}", f"{s['t_naive']:.1f}/{s['t_hac']:.1f}", f"{tri['null_ic_p95']:.4f}",
                  tri["verdict"], f"{uniq:.2f}", " / ".join(f"{x:.3f}" for x in dec.values),
                  ",".join(f.name for f in flags) or "-", "PASS" if g1 else "fail")
    con.print(t)


@app.command()
def backtest(config: str = typer.Option(None), out: str = "reports", family: str = typer.Option(None),
             hypothesis: str = "", no_overlay: bool = False):
    """Backtest on the dev window with costs, cost grid and tear sheet; records a trial (with its returns) in the
    hash-chained ledger, so effective-K deflation, PBO and the Reality Check see every attempt."""
    from quantfund.core.hashing import frame_hash
    from quantfund.pipeline import backtest as bt
    from quantfund.pipeline import compute_targets, load_panel
    from quantfund.research.ledger import Ledger, Trial
    from quantfund.research.report import tearsheet

    cfg = _cfg(config)
    full = load_panel(cfg)
    data_hash = frame_hash(full.frame[["date", "symbol", "close"]])
    panel = _dev_view(cfg, full)
    targets = compute_targets(panel, cfg)
    res = bt(panel, cfg, targets, use_overlay=not no_overlay)
    grid = {k: bt(panel, cfg, targets, cost_multiplier=k, use_overlay=not no_overlay).returns for k in (0.0, 2.0, 3.0)}
    grid[1.0] = res.returns
    grid = dict(sorted(grid.items()))
    ledger = Ledger(cfg.ledger_path)
    pre = _prereg(cfg)
    fam = family or (pre.family if pre else cfg.strategy)
    bench = panel.field("close", adjusted=True)[cfg.data.benchmark] if cfg.data.benchmark in panel.symbols else None
    m = res.summary()
    trial = Trial(family=fam, hypothesis=hypothesis or (pre.hypothesis if pre else f"{cfg.strategy} default"),
                  config=cfg.model_dump(), data_hash=data_hash,
                  metrics={k: m[k] for k in ("sharpe", "cagr", "max_drawdown", "annual_turnover")},
                  eval_window=(str(res.returns.index[0].date()), str(res.returns.index[-1].date())),
                  evidence="dev_backtest" if cfg.research.dev_end else "full_sample",  # full sample can never be locked
                  prereg_hash=pre.hash() if pre else None,
                  exploratory=bool(pre and not pre.in_grid(cfg.params)))
    ledger.record(trial, returns=res.returns.iloc[1:])
    cohort = ledger.cohort_report(fam)  # Reality Check hurdle = cash: zero excess return for a long/short book
    k_eff = cohort.get("er_k", 1.0) or 1.0
    text = tearsheet(res, bench, grid, n_trials=max(k_eff, 1.0), title=f"{cfg.name}: {cfg.strategy}")
    if cohort.get("raw_k", 0) >= 2:
        text += ("\n\n## Cohort (family '" + fam + "')\n"
                 f"- trials: raw K {cohort['raw_k']:.0f} · effective K (eigen-entropy) {cohort['er_k']:.2f} · MP K {cohort['mp_k']:.0f}\n"
                 f"- best trial DSR: {cohort['dsr_er_k']:.3f} (effective K) vs {cohort['dsr_raw_k']:.3f} (raw K)\n"
                 f"- PBO (CSCV): {cohort.get('pbo_pbo', float('nan')):.3f}  ·  Reality Check p: {cohort['reality_check_p']:.3f}")
    Path(out).mkdir(parents=True, exist_ok=True)
    path = Path(out) / f"{cfg.strategy}_tearsheet.md"
    path.write_text(text)
    con.print(text)
    con.print(f"\n[bold]tear sheet:[/bold] {path}  ·  trial {trial.trial_id} · family '{fam}': {ledger.n_trials(fam)} trials")


@app.command()
def lint(paths: list[str] = typer.Argument(None)):
    """Static look-ahead / leakage linter (SPEC-11 §11.3). Exit code 1 on any ERROR."""
    from quantfund.devtools.leaklint import leaklint

    found = leaklint(paths or ["src/quantfund"])
    for f in found:
        con.print(str(f))
    errors = [f for f in found if f.severity == "ERROR"]
    con.print(f"{len(found)} findings, {len(errors)} errors")
    raise typer.Exit(1 if errors else 0)


@app.command()
def cohort(family: str = typer.Option(...), config: str = typer.Option(None)):
    """Selection-bias report for a trial family: raw/effective K, DSR, PBO, Reality Check (SPEC-11 §11.4)."""
    from quantfund.research.ledger import Ledger

    cfg = _cfg(config)
    rep = Ledger(cfg.ledger_path).cohort_report(family)
    con.print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()})


@app.command()
def lock(config: str = typer.Option(...)):
    """Lock the preregistered family: candidate set = all non-exploratory dev trials; selects argmax of the
    prereg metric. One lock per family, ever (SPEC-11 §11.6)."""
    from quantfund.research.ledger import Ledger
    from quantfund.research.lifecycle import CandidateSet, Lifecycle

    cfg = _cfg(config)
    pre = _prereg(cfg)
    if pre is None:
        raise typer.BadParameter("config.research.prereg is required to lock")
    ledger = Ledger(cfg.ledger_path)
    ids = [t["trial_id"] for t in ledger.trials(pre.family) if not t.get("exploratory")]
    cs = CandidateSet.create(ledger, ids, pre)
    lk = Lifecycle(cfg.research.lifecycle_dir, ledger).lock(cs, pre)
    con.print({"locked": lk.selected_trial, "metric": lk.metric, "values": lk.metric_values, "code_rev": lk.code_rev[:10]})


@app.command()
def holdout(config: str = typer.Option(...)):
    """Run the locked trial once on the holdout window and judge it ONLY by the preregistered rules."""
    from quantfund.core.config import FundConfig as FC
    from quantfund.core.hashing import frame_hash
    from quantfund.pipeline import backtest as bt
    from quantfund.pipeline import load_panel
    from quantfund.research.ledger import Ledger, Trial
    from quantfund.research.lifecycle import Lifecycle

    cfg = _cfg(config)
    pre = _prereg(cfg)
    ledger = Ledger(cfg.ledger_path)
    lc = Lifecycle(cfg.research.lifecycle_dir, ledger)
    lk = lc.get_lock(pre.family)
    locked_cfg = FC.model_validate(ledger.get(lk.selected_trial)["config"])
    full = load_panel(locked_cfg)
    data_hash = frame_hash(full.frame[["date", "symbol", "close"]])
    h0, h1 = (str(d) for d in pre.holdout_window)

    def run(_lock):
        res = bt(full.between(end=h1), locked_cfg)
        r = res.returns.loc[h0:h1]
        from quantfund.backtest.metrics import performance

        m = performance(r)
        ledger.record(Trial(family=pre.family, hypothesis="HOLDOUT of " + lk.selected_trial,
                            config=locked_cfg.model_dump(), metrics=m, data_hash=data_hash, evidence="holdout",
                            eval_window=(h0, h1), prereg_hash=pre.hash(), supersedes=lk.selected_trial), returns=r)
        return m

    out = lc.run_holdout(pre.family, run, pre, ledger.get(lk.selected_trial)["config_hash"], data_hash)
    con.print({"passed": out["passed"], "sharpe": round(out["metrics"]["sharpe"], 3),
               "max_drawdown": round(out["metrics"]["max_drawdown"], 3), "state": lc.state(pre.family).value})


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
