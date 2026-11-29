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
    """Load data, validate (fail-closed report), and write a versioned snapshot. Vendor fetches archive the raw
    payload beside the dataset (SPEC-09 §09.4); a configured second source is cross-checked (§09.9)."""
    from quantfund.data import validate_panel
    from quantfund.data.adapters import CSVFetcher, YFinanceFetcher
    from quantfund.data.adapters.base import run
    from quantfund.data.store import ParquetStore
    from quantfund.data.validate import cross_source_check
    from quantfund.pipeline import load_panel

    cfg = _cfg(config)
    st = ParquetStore(store)
    d = cfg.data
    params = {"symbols": d.symbols, "start": d.start, "end": d.end}
    if d.source == "csv":
        panel = run(CSVFetcher(d.csv_dir), params, store=st, name="prices")
    elif d.source == "yfinance":
        panel = run(YFinanceFetcher(), params, store=st, name="prices")
    else:
        panel = load_panel(cfg)
        st.write("prices", panel.frame, {"source": "synthetic", "seed": d.synthetic_seed})
        st.write("secmaster", panel.secmaster.df, {"source": "synthetic", "contract": "secmaster"})
        st.write("reference", panel.reference.df.astype({"value": str}), {"source": "synthetic", "contract": "C1b"})
    rep = validate_panel(panel, secmaster=getattr(panel, "secmaster", None))
    if d.secondary_csv_dir:
        second = run(CSVFetcher(d.secondary_csv_dir), params)
        rep.issues += cross_source_check(panel, second)
    con.print(f"{panel}\nvalidation: {'OK' if rep.ok else 'ERRORS'} — {rep.summary()}")
    con.print(f"stored prices v={st.versions('prices')[-1]} in {store}/")


@app.command("data-verify")
def data_verify(name: str = "prices", store: str = "data_store", version: int = typer.Option(None),
                csv_dir: str = typer.Option(None, help="directory for a csv-fetched dataset")):
    """Re-derive a stored dataset from its archived raw payload (no network) and compare hashes (AC-09.4.2)."""
    from quantfund.data.adapters import CSVFetcher
    from quantfund.data.adapters.base import REGISTRY, reproduce
    from quantfund.data.store import ParquetStore

    st = ParquetStore(store)
    meta = st.meta(name, version)
    if "raw_sha256" not in meta:
        con.print(f"{name}: no archived raw payload (source={meta.get('source')}); nothing to verify")
        raise typer.Exit(1)
    f = CSVFetcher(csv_dir or ".") if meta["fetcher"] == "csv" else REGISTRY[meta["fetcher"]]()
    ok, detail = reproduce(st, name, f, version)
    con.print(f"[{'green' if ok else 'red'}]{'REPRODUCED' if ok else 'MISMATCH'}[/] {name} v={meta['version']}: {detail}")
    if not ok:
        raise typer.Exit(1)


@app.command("edgar-timing")
def edgar_timing(acceptance: str = typer.Option(None, help="EDGAR acceptanceDateTime, Eastern"),
                 filing_date: str = typer.Option(None)):
    """When can a filing first be decided on? (SPEC-09 §09.5 conservative timing rule)"""
    from quantfund.data.adapters.sec import filing_available_at, first_decision_close, parse_acceptance

    av = filing_available_at(parse_acceptance(acceptance), filing_date)
    con.print({"available_at_utc": av.isoformat(), "available_at_et": av.tz_convert("America/New_York").isoformat(),
               "first_decision_close": str(first_decision_close(av).date())})


@app.command("edgar-fetch")
def edgar_fetch(kind: str = typer.Option(..., help="fundamentals | form4 | 13f"),
                ciks: str = typer.Option(..., help="comma-separated CIKs (issuers; 13F: filers)"),
                since: str = typer.Option(None), store: str = "data_store", cache: str = "data_store/raw/edgar"):
    """Fetch SEC EDGAR data (needs QF_SEC_USER_AGENT), archive raw responses, append to the store (SPEC-09)."""
    from quantfund.data.adapters.sec import EdgarClient
    from quantfund.data.edgar_ingest import fetch_13f, fetch_form4, fetch_fundamentals, store_append_only
    from quantfund.data.store import ParquetStore

    client = EdgarClient(cache_dir=cache)
    st = ParquetStore(store)
    ids = [c.strip() for c in ciks.split(",") if c.strip()]
    if kind == "fundamentals":
        v = store_append_only(st, "fundamentals", fetch_fundamentals(client, ids))
    elif kind == "form4":
        import pandas as pd

        v = store_append_only(st, "form4", pd.concat([fetch_form4(client, c, since) for c in ids], ignore_index=True),
                              key=["doc_id", "owner", "date", "code", "shares", "price"])
    elif kind == "13f":
        import pandas as pd

        v = store_append_only(st, "holdings13f", pd.concat([fetch_13f(client, c, since) for c in ids],
                                                           ignore_index=True),
                              key=["doc_id", "filer", "cusip", "put_call", "sh_prn"])
    else:
        raise typer.BadParameter("kind must be fundamentals, form4 or 13f")
    con.print(f"stored {kind} v={v} in {store}/ (raw responses in {cache}/)")


@app.command("secmaster-build")
def secmaster_build(vendor_dir: str = typer.Option(..., help="directory with securities.csv [+ ticker_history.csv]"),
                    edgar: bool = typer.Option(False, help="cross-check today's tickers against EDGAR (needs "
                                               "QF_SEC_USER_AGENT)"),
                    submissions: bool = typer.Option(False, help="also fetch each CIK's submissions (first filing, "
                                                     "renames, deregistration): one request per CIK"),
                    store: str = "data_store"):
    """Security master v2 (SPEC-17 §17.1): ticker history from the vendor, CIKs from EDGAR, conflicts reported."""
    import pandas as pd

    from quantfund.data.secmaster_build import assemble, from_edgar, from_vendor, load_securities
    from quantfund.data.store import ParquetStore

    sec, hist = load_securities(vendor_dir)
    vendor = from_vendor(sec, hist)
    ed = None
    if edgar:
        from quantfund.data.adapters.sec import EdgarClient

        client = EdgarClient(cache_dir=Path(store) / "raw" / "edgar")
        tick = client.company_tickers()
        ciks = {str(int(float(c))) for c in sec.get("cik", pd.Series(dtype=str)).dropna()}
        subs = {c: client.submissions(c) for c in sorted(ciks)} if submissions else None
        ed = from_edgar(tick, subs)
    sm, issues = assemble(vendor, ed)
    ParquetStore(store).write("secmaster", sm.df, {"source": "vendor+edgar" if edgar else "vendor",
                                                   "issues": len(issues), "contract": "secmaster"})
    n_dead = int(sec["last_date"].notna().sum()) if "last_date" in sec else 0
    con.print({"securities": len(sec), "delisted": n_dead, "rows": len(sm.df), "issues": len(issues)})
    for kind, detail in issues[:20]:
        con.print(f"  [yellow]{kind}[/yellow] {detail}", highlight=False)
    if n_dead == 0:
        con.print("[yellow]no delisted securities in securities.csv: a real multi-year universe always has some; "
                  "check the vendor export includes dead companies[/yellow]")


@app.command("cusip-map")
def cusip_map(cusips: str = typer.Option(..., help="text file with one CUSIP per line"),
              store: str = "data_store"):
    """Map CUSIPs to FIGI and today's ticker via OpenFIGI (optional key QF_OPENFIGI_KEY); raw responses archived,
    unmapped CUSIPs reported, never guessed (SPEC-17 §17.1)."""
    from quantfund.data.adapters.openfigi import OpenFIGIClient
    from quantfund.data.store import ParquetStore

    items = [x.strip() for x in Path(cusips).read_text().splitlines() if x.strip()]
    mapped, unmapped = OpenFIGIClient(cache_dir=Path(store) / "raw" / "openfigi").map_cusips(items)
    st = ParquetStore(store)
    st.write("cusip_map", mapped, {"source": "openfigi", "requested": len(set(items)), "unmapped": len(unmapped)})
    if len(unmapped):
        st.write("cusip_unmapped", unmapped, {"source": "openfigi"})
    con.print({"requested": len(set(items)), "mapped": len(mapped), "unmapped": len(unmapped),
               "by_reason": unmapped["reason"].value_counts().to_dict() if len(unmapped) else {}})


@app.command("congress-fetch")
def congress_fetch(year: int = typer.Option(..., help="disclosure year (the House Clerk's <YEAR>FD index)"),
                   since: str = typer.Option(None, help="only PTRs filed on/after YYYY-MM-DD"),
                   limit: int = typer.Option(None, help="at most N new PTRs (newest), for a trial run"),
                   store: str = "data_store"):
    """House Periodic Transaction Reports (SPEC-17 §17.5): index + electronic PTRs, text via pdftotext, raw bundle
    archived, rows appended (never rewritten). Paper-filed PTRs are counted and skipped."""
    from quantfund.data.congress import HouseClient, ingest
    from quantfund.data.store import ParquetStore

    rows, rep = ingest(HouseClient(cache_dir=Path(store) / "raw" / "house"), ParquetStore(store), year, since, limit)
    con.print(rep)
    if len(rows):
        top = rows[rows["asset_type"] == "ST"].groupby(["exch_ticker", "type"]).size().sort_values().tail(8)
        con.print(top.to_dict())


@app.command("provider-fetch")
def provider_fetch(provider: str = typer.Option(..., help="fmp | equibles"),
                   dataset: str = typer.Option(..., help="fmp: prices, universe, profiles, fundamentals, insiders, "
                                               "congress · equibles: prices, profiles, fundamentals, insiders, congress, "
                                               "short_interest, fails_to_deliver, beneficial_ownership"),
                   symbols: str = typer.Option(..., help="comma-separated tickers"),
                   start: str = typer.Option(None), end: str = typer.Option(None), store: str = "data_store"):
    """Fetch from a paid provider (SPEC-18; keys QF_FMP_KEY / QF_EQUIBLES_KEY in .env), validate against the data
    schema, archive raw responses (keys redacted) and append to the store."""
    from quantfund.data.providers import equibles, fmp
    from quantfund.data.providers.ingest import ingest
    from quantfund.data.store import ParquetStore

    raw = Path(store) / "raw" / provider
    c = fmp.client(cache_dir=raw) if provider == "fmp" else equibles.client(cache_dir=raw)
    _, rep = ingest(provider, dataset, [s.strip().upper() for s in symbols.split(",") if s.strip()],
                    ParquetStore(store), c, start=start, end=end)
    con.print(rep)


@app.command()
def schema(validate: bool = typer.Option(False, help="check every stored dataset against its schema"),
           store: str = "data_store", name: str = typer.Option(None, help="show one dataset's columns")):
    """The operational data schema (SPEC-18 §18.4): every dataset and state file, its columns, keys and time
    columns. Full documentation: docs/reference/data_schema.md."""
    from quantfund.data import schema as S

    if name:
        sc = S.get(name)
        t = Table(title=f"{sc.name} ({sc.kind}) · {sc.location}")
        for c in ("column", "type", "description"):
            t.add_column(c)
        for k, col in sc.columns.items():
            t.add_row(k + ("" if col.required else " (optional)"), col.dtype, col.doc)
        con.print(t)
        con.print({"key": sc.key, "event_time": sc.event_time, "knowledge_time": sc.knowledge_time})
        return
    if validate:
        from quantfund.data.store import ParquetStore

        st, bad = ParquetStore(store), 0
        for p in sorted(Path(store).iterdir()) if Path(store).exists() else []:
            if p.is_dir() and st.versions(p.name) and p.name in S.BY_NAME:
                issues = S.validate(p.name, st.read(p.name))
                bad += bool(issues)
                con.print(f"{'OK ' if not issues else 'BAD'} {p.name}: {issues[:3] if issues else st.versions(p.name)[-1]}")
        raise typer.Exit(1 if bad else 0)
    t = Table(title="quantfund data schema")
    for c in ("dataset", "kind", "key", "knowledge time", "location"):
        t.add_column(c)
    for sc in S.SCHEMAS:
        t.add_row(sc.name, sc.kind, ", ".join(sc.key), sc.knowledge_time or "", sc.location)
    con.print(t)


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
             hypothesis: str = "", no_overlay: bool = False,
             strategy: str = typer.Option(None, help="override the config's strategy"),
             runs: str = typer.Option("runs", help="run bundles folder (SPEC-19 §19.1)")):
    """Backtest on the dev window with costs, cost grid and tear sheets; writes an immutable run bundle and records a
    trial (with its returns and run id) in the hash-chained ledger, so effective-K deflation, PBO and the Reality
    Check see every attempt."""
    from quantfund.core.hashing import frame_hash
    from quantfund.pipeline import backtest as bt
    from quantfund.pipeline import compute_scores, compute_targets, load_panel
    from quantfund.research.lifecycle import git_dirty, git_rev
    from quantfund.research.runs import write_bundle
    from quantfund.research.ledger import Ledger, Trial
    from quantfund.data.adapters import survivorship_safe
    from quantfund.research.report import tearsheet

    cfg = _cfg(config)
    if strategy:
        cfg = cfg.model_copy(update={"strategy": strategy})
    full = load_panel(cfg)
    data_hash = frame_hash(full.frame[["date", "symbol", "close"]])
    panel = _dev_view(cfg, full)
    scores = compute_scores(panel, cfg)
    targets = compute_targets(panel, cfg, scores=scores)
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
                  exploratory=bool(pre and not pre.in_grid(cfg.params)),
                  survivorship_unsafe=not survivorship_safe(cfg.data.source))
    # The bundle is written BEFORE the trial is recorded, so a trial never points at a missing bundle. Its deflation
    # uses raw K (every trial in the family, this one included): exact, and more conservative than effective K.
    raw_k = float(ledger.n_trials(fam) + 1)
    md = tearsheet(res, bench, grid, n_trials=raw_k, title=f"{cfg.name}: {cfg.strategy}")
    run_id = write_bundle(runs, cfg=cfg, result=res, trial=trial, data_hash=data_hash, code_rev=git_rev(),
                          dirty=git_dirty(), bench_close=bench, scores=scores,
                          open_px=panel.field("open", adjusted=True), asset_close=panel.field("close", adjusted=True),
                          cost_grid=grid, n_trials=raw_k, tearsheet_md=md)
    ledger.record(trial, returns=res.returns.iloc[1:])
    if trial.survivorship_unsafe:
        con.print(f"[yellow]data source '{cfg.data.source}' drops delisted companies: this trial is stamped "
                  "survivorship_unsafe and can never be locked (SPEC-17 §17.1)[/yellow]")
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
    con.print(f"[bold]run bundle:[/bold] {Path(runs) / run_id}  (open returns_tear_sheet.html)")


@app.command("runs-list")
def runs_list(runs: str = "runs", strategy: str = typer.Option(None), limit: int = 20):
    """List run bundles, newest first, with headline metrics (SPEC-19 §19.1)."""
    from rich.table import Table

    from quantfund.research.runs import HEADLINE, index

    rows = [r for r in index(runs) if strategy is None or r["strategy"] == strategy][::-1][:limit]
    t = Table()
    t.add_column("run_id", no_wrap=True, min_width=24)
    for c in ("strategy", "family", "evidence", *HEADLINE):
        t.add_column(c)
    for r in rows:
        t.add_row(r["run_id"], r["strategy"], r["family"], r.get("evidence", ""),
                  *("—" if r.get(k) is None else f"{r[k]:.3f}" for k in HEADLINE))
    con.print(t if rows else f"no run bundles in {runs}/")


@app.command("runs-show")
def runs_show(run_id: str = typer.Argument(..., help="run id or unique prefix"), runs: str = "runs"):
    """Show one bundle: identity, headline metrics and its files."""
    import json

    from quantfund.research.runs import HEADLINE, resolve

    p = resolve(runs, run_id)
    m = json.loads((p / "manifest.json").read_text())
    net = json.loads((p / "metrics.json").read_text())["net"]
    for k in ("run_id", "strategy", "family", "trial_id", "evidence", "eval_window", "config_hash", "data_source",
              "data_hash", "code_rev", "code_dirty", "survivorship_unsafe", "created_at"):
        con.print(f"{k:>20}: {m.get(k)}")
    con.print("  " + " · ".join(f"{k} {net.get(k):.3f}" for k in HEADLINE if net.get(k) is not None))
    con.print(f"{'tear sheets':>20}: {p / 'returns_tear_sheet.html'}")


@app.command("runs-compare")
def runs_compare(a: str = typer.Argument(...), b: str = typer.Argument(...), runs: str = "runs"):
    """What changed between two run bundles: config keys, data and code identity, headline metrics."""
    from quantfund.research.runs import compare, resolve

    d = compare(resolve(runs, a), resolve(runs, b))
    con.print(f"[bold]{d['a']}[/bold]  vs  [bold]{d['b']}[/bold]")
    for section in ("identity", "config"):
        con.print(f"\n[bold]{section}[/bold]" + ("" if d[section] else ": identical"))
        for k, (x, y) in d[section].items():
            con.print(f"  {k}: {x} → {y}")
    con.print("\n[bold]metrics[/bold]")
    for k, (x, y) in d["metrics"].items():
        f = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
        con.print(f"  {k:>16}: {f(x)} → {f(y)}")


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
    """Production run: the paper venue by default, or the real broker in ``execution.venue`` (SPEC-20).
    Idempotent, calendar-gated, fail-closed preflight."""
    from quantfund.execution.broker import PaperBroker
    from quantfund.execution.venues.factory import make_broker
    from quantfund.live import run_daily
    from quantfund.pipeline import cost_model, load_panel

    cfg = _cfg(config)
    panel = load_panel(cfg)
    venue = make_broker(cfg)
    if venue is not None:
        venue.connect()
        broker = venue
    else:
        broker = PaperBroker(cfg.initial_capital, cost_model(cfg), state_path=Path(cfg.state_dir) / "paper_broker.json",
                             fill_mode="next_open")
    d = as_of or str(panel.dates[-1].date())
    import pandas as pd

    day = pd.Timestamp(d)
    if venue is None and broker.open_orders() and not dry_run and day in panel.dates:
        # paper venue: yesterday's market-on-open orders fill at today's open, before today's run
        from quantfund.live.replay import liquidity_inputs

        prev = panel.dates[panel.dates < day][-1]
        adv_usd, adv_sh, sig = liquidity_inputs(panel)
        ratios = (panel.field("adj_factor").loc[day] / panel.field("adj_factor").loc[prev]).dropna()
        broker.apply_corporate_actions(ratios[ratios != 1].to_dict())
        filled = broker.settle(panel.field("open").loc[day].dropna().to_dict(), ts=f"{d}T14:30:00+00:00",
                               adv_shares=adv_sh.loc[prev].to_dict(), max_participation=cfg.execution.max_participation,
                               adv_notional=adv_usd.loc[prev].to_dict(), sigma=sig.loc[prev].to_dict())
        con.print(f"settled {len(filled)} working orders at the {d} open")
    from quantfund.core.notify import Notifier

    try:
        out = run_daily(cfg, panel, broker, d, dry_run=dry_run, force=force, notifier=Notifier.from_env(cfg.state_dir))
    finally:
        if venue is not None:
            venue.disconnect()
    con.print(f"[bold]{out.status}[/bold] {out.as_of}")
    if out.detail and not dry_run:
        con.print({k: v for k, v in out.detail.items() if k in ("status", "nav", "n_orders", "n_accepted", "rejected")})


@app.command()
def approve(stage: str = typer.Option(..., help="shadow|paper|live"), by: str = typer.Option(...),
            days: int = 90, config: str = typer.Option(None), lock_id: str = typer.Option(None),
            report_sha256: str = typer.Option(None, help="qualification/monitoring report hash (required for live)")):
    """Grant an expiring approval for the current config hash (SPEC-08 §08.4)."""
    from quantfund.execution.broker import Mode
    from quantfund.live.governance import ApprovalStore, new_approval

    cfg = _cfg(config)
    m = Mode(stage)
    if m == Mode.LIVE and not report_sha256:
        raise typer.BadParameter("a LIVE approval must reference a passed qualification report (--report-sha256)")
    a = new_approval(cfg, m, by, days, lock_id=lock_id, monitoring_report_sha256=report_sha256)
    ApprovalStore(cfg.state_dir).grant(a)
    con.print(a.model_dump(mode="json"))


@app.command()
def promotion(stage: str = typer.Option(..., help="stage being promoted FROM: shadow|paper"),
              backtest_sharpe: float = typer.Option(None), config: str = typer.Option(None)):
    """Machine-checked promotion report from the journal (sessions, realization, incidents, recon breaks, costs)."""
    from quantfund.execution.broker import Mode
    from quantfund.execution.tca import tca_from_journal, tca_summary
    from quantfund.live.governance import promotion_report
    from quantfund.live.runner import StateStore
    from quantfund.pipeline import cost_model, load_panel

    cfg = _cfg(config)
    ev = StateStore(cfg.state_dir).journal.events()
    summ = tca_summary(tca_from_journal(ev, load_panel(cfg).field("open"), cost_model(cfg)), cost_model(cfg))
    con.print(promotion_report(ev, Mode(stage), backtest_sharpe, summ.get("realised_model_ratio")))


@app.command()
def tca(config: str = typer.Option(None)):
    """Implementation shortfall per fill: overnight gap vs execution cost vs commission; impact re-estimate."""
    from quantfund.execution.tca import tca_from_journal, tca_summary
    from quantfund.live.runner import StateStore
    from quantfund.pipeline import cost_model, load_panel

    cfg = _cfg(config)
    panel = load_panel(cfg)
    df = tca_from_journal(StateStore(cfg.state_dir).journal.events(), panel.field("open"), cost_model(cfg))
    con.print(tca_summary(df, cost_model(cfg)))


@app.command()
def replay(config: str = typer.Option(None), sessions: int = 250):
    """Backtest ⇄ live parity: run the real daily runner against a shadow venue over the last N sessions and diff
    it against run_backtest (SPEC-08 §08.7)."""
    from quantfund.live.replay import backtest_for_replay, parity_report, replay_live
    from quantfund.pipeline import load_panel

    cfg = _cfg(config)
    panel = load_panel(cfg)
    start, end = panel.dates[-sessions], panel.dates[-1]
    rp = replay_live(cfg, panel, start, end)
    bt, targets = backtest_for_replay(cfg, panel, start, end)
    con.print(parity_report(rp, bt, targets, start))


@app.command()
def qualify(config: str = typer.Option(None), out: str = "reports/qualification.json", min_sessions: int = 60):
    """Paper-qualification gate before LIVE: contract suite, 20 fault drills, kill-switch and HALT drills, and
    >= N forward paper sessions with zero reconciliation breaks (SPEC-08 §08.10)."""
    import json

    from quantfund.execution.broker import PaperBroker
    from quantfund.live.qualify import run_qualification
    from quantfund.pipeline import cost_model, load_panel

    cfg = _cfg(config)
    rep = run_qualification(cfg, load_panel(cfg), lambda: PaperBroker(cfg.initial_capital, cost_model(cfg), fill_mode="immediate"),
                            real_state_dir=cfg.state_dir, min_sessions=min_sessions)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=2))
    failed = [f"{c['group']}/{c['name']}: {c['detail']}" for c in rep["checks"] if not c["ok"]]
    con.print({"passed": rep["passed"], "checks": rep["n_checks"], "failed": failed, "sha256": rep["sha256"], "report": out})
    raise typer.Exit(0 if rep["passed"] else 1)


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
def risk(config: str = typer.Option(None), as_of: str = typer.Option(None)):
    """Factor risk model (SPEC-10) at a date: R², factor vs specific risk and top factor contributions of the
    strategy's latest target book."""
    import numpy as np
    import pandas as pd

    from quantfund.pipeline import compute_targets, load_panel
    from quantfund.risk.factor_model import FactorModel, FactorModelConfig

    cfg = _cfg(config)
    panel = load_panel(cfg)
    t = pd.Timestamp(as_of) if as_of else panel.dates[-1]
    fm = FactorModel(panel, getattr(panel, "reference", None), getattr(panel, "secmaster", None),  # leaklint: allow QL004 per-date cross-sections; risk_model(t) uses only dates <= t-2
                     FactorModelConfig(min_sector_names=3, min_names=10)).fit(end=t)
    rm = fm.risk_model(t)
    tg = compute_targets(panel.between(end=t), cfg).dropna(how="all")
    w = tg.iloc[-1].fillna(0.0)
    w = w[w != 0].reindex(rm.B.index).dropna()
    d = rm.risk_decomp(w)
    con.print({"asof": str(t.date()), "factors": list(rm.F.columns), "median_r2": round(float(fm.r2.median()), 3),
               "book_vol_ann": round(float(np.sqrt(d["total_var"] * 252)), 4),
               "factor_share": round(d["factor_share"], 3),
               "exposures": rm.exposures(w).round(3).to_dict(),
               "top_contrib": (d["factor_contrib"].head(5) / d["total_var"]).round(3).to_dict()})


@app.command()
def g2b(config: str = typer.Option(None), intended: str = typer.Option("", help="comma-separated intended factors"),
        n_placebo: int = 200, seed: int = 0, strategy: str = typer.Option(None, help="override the strategy")):
    """Research gate G2b (SPEC-10 §10.4) on the development window: residual IC, alpha vs factor returns,
    placebo, unintended exposures."""
    from quantfund.pipeline import compute_scores, compute_targets, load_panel
    from quantfund.research.attribution import g2b_report
    from quantfund.risk.factor_model import FactorModel, FactorModelConfig

    cfg = _cfg(config)
    if strategy:
        cfg = cfg.model_copy(update={"strategy": strategy})
    panel = _dev_view(cfg, load_panel(cfg))
    fm = FactorModel(panel, getattr(panel, "reference", None), getattr(panel, "secmaster", None),  # leaklint: allow QL004 dev-window view only; per-date cross-sections
                     FactorModelConfig(min_sector_names=3, min_names=10)).fit()
    scores = compute_scores(panel, cfg)
    rep = g2b_report(scores, compute_targets(panel, cfg, scores=scores), fm,
                     intended=[x for x in intended.split(",") if x], n_placebo=n_placebo, seed=seed)
    con.print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k != "attribution"})


@app.command()
def brief(config: str = typer.Option(None), as_of: str = typer.Option(None, help="session to judge against "
          "(YYYY-MM-DD); default: the latest session whose run should be done by now"),
          html: str = typer.Option(None, help="also write a self-contained HTML brief to this path"),
          json_out: bool = typer.Option(False, "--json", help="print the brief as JSON (for a watchdog)"),
          no_data: bool = typer.Option(False, "--no-data", help="skip market data (freshness, costs, exposure)"),
          check: bool = typer.Option(False, help="exit code 1 if any item needs action"),
          qualification: str = "reports/qualification.json"):
    """Operator daily brief (SPEC-15): one ranked, read-only list of what needs a human now."""
    import json

    from quantfund.live.brief import Severity, build_brief, render_html
    from quantfund.pipeline import load_panel

    cfg = _cfg(config)
    panel = None if no_data else load_panel(cfg)
    b = build_brief(cfg, panel=panel, as_of=as_of, config_path=config, qualification_path=qualification)
    if html:
        Path(html).parent.mkdir(parents=True, exist_ok=True)
        Path(html).write_text(render_html(b))
    if json_out:
        print(json.dumps(b.to_dict(), indent=2, default=str))
    else:
        style = {Severity.ACT: "bold red", Severity.WATCH: "yellow", Severity.INFO: "cyan", Severity.OK: "green"}
        label = {Severity.ACT: "ACT", Severity.WATCH: "WATCH", Severity.INFO: "INFO", Severity.OK: "OK"}
        k = b.kpis
        con.print(f"[bold]Daily brief[/bold] · {b.strategy} {b.version} · session {b.as_of.date()} · "
                  f"config {b.config_hash}")
        nums = []
        if "nav" in k:
            nums += [f"NAV {k['nav']:,.0f}", f"day {k['day_ret']:+.2%}", f"drawdown {k['drawdown']:+.2%}"]
        nums += [f"{k.get('sessions', 0)} sessions", f"{k.get('working_orders', 0)} working orders"]
        if "gross" in k:
            nums += [f"gross {k['gross']:.0%}", f"net {k['net']:+.0%}"]
        con.print(" · ".join(nums))
        con.print("[bold]" + " · ".join(f"{n} {s}" for s, n in b.counts.items() if n) + "[/bold]")
        for title, sevs in (("Action queue", (Severity.ACT, Severity.WATCH)), ("Context", (Severity.INFO,)),
                            ("Checked and fine", (Severity.OK,))):
            items = b.by_severity(*sevs)
            con.print(f"\n[bold underline]{title}[/bold underline]")
            if not items:
                con.print("  nothing needs attention")
            for i in items:
                con.print(f"  [{style[i.severity]}]{label[i.severity]:<5}[/] [dim]{i.area:<10}[/dim] {i.title}",
                          highlight=False)
                if i.detail:
                    con.print(f"        [dim]{i.detail}[/dim]", highlight=False)
                if i.command:
                    con.print(f"        → {i.command}", markup=False, highlight=False)
        if html:
            con.print(f"\nHTML brief written to {html}")
    if check and b.worst >= Severity.ACT:
        raise typer.Exit(1)


@app.command()
def dashboard(port: int = 8501, root: str = typer.Option(".", help="project root (configs/, state/, research/)"),
              print_only: bool = typer.Option(False, "--print", help="print the launch command and exit")):
    """Dashboard and control panel (SPEC-16). Binds 127.0.0.1 only: there is no authentication layer."""
    import os
    import shutil
    import subprocess
    import sys

    app_path = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.address", "127.0.0.1",
           "--server.port", str(port), "--server.headless", "true", "--browser.gatherUsageStats", "false",
           "--client.toolbarMode", "minimal", "--theme.primaryColor", "#7c3aed"]
    if print_only:
        print(" ".join(cmd))
        return
    if shutil.which("streamlit") is None and subprocess.run([sys.executable, "-c", "import streamlit"],
                                                            capture_output=True).returncode != 0:
        raise typer.BadParameter("streamlit is not installed: uv sync --extra dashboard")
    con.print(f"dashboard on http://127.0.0.1:{port}  (Ctrl-C to stop)")
    subprocess.run(cmd, cwd=root, env=os.environ | {"QF_DASHBOARD_ROOT": "."})


@app.command()
def docs(check: bool = typer.Option(False, help="exit 1 if any generated doc is stale (CI)"),
         root: str = typer.Option(".", help="project root")):
    """Regenerate the codebase reference, traceability matrix, layer dependencies and knowledge graph from the
    source tree, specs and tests (docs/reference/, docs/knowledge_graph.*)."""
    from quantfund.devtools import docgen

    if check:
        bad = docgen.stale(root)
        con.print({"stale": bad} if bad else "generated docs are up to date")
        raise typer.Exit(1 if bad else 0)
    changed = docgen.write(root)
    con.print({"written": changed} if changed else "generated docs already up to date")


@app.command("production-promote")
def production_promote(run: str = typer.Option(..., help="run bundle id or unique prefix"),
                       by: str = typer.Option(...), reason: str = typer.Option(...),
                       config: str = typer.Option(None), runs: str = "runs"):
    """Make a run bundle the next production version. Refused unless its trial is the locked selection of a family
    that passed its holdout, the data includes dead companies, the code is clean and a current approval covers this
    exact config (SPEC-19 §19.5)."""
    from quantfund.live.governance import ApprovalStore
    from quantfund.live.production import Production, ProductionError
    from quantfund.research.ledger import Ledger
    from quantfund.research.lifecycle import Lifecycle, git_dirty
    from quantfund.research.runs import resolve

    cfg = _cfg(config)
    ledger = Ledger(cfg.ledger_path)
    try:
        bundle = resolve(runs, run)
        v = Production(cfg.state_dir).promote(cfg, bundle, ledger, Lifecycle(cfg.research.lifecycle_dir, ledger),
                                              ApprovalStore(cfg.state_dir), by, reason, git_dirty())
    except (ProductionError, FileNotFoundError) as e:
        con.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    con.print(f"[bold]production v{v['version']}[/bold]: run {v['run_id']} · trial {v['trial_id']} · "
              f"{v['approval']['stage']} approval by {v['approval']['approved_by']}")


@app.command("production-rollback")
def production_rollback(by: str = typer.Option(...), reason: str = typer.Option(...), config: str = typer.Option(None),
                        runs: str = "runs", config_out: str = typer.Option(None, help="also write the restored "
                                                                                       "version's config here")):
    """Re-point production to the version before the current one (appends a new version; nothing is rewritten)."""
    from quantfund.live.production import Production, ProductionError, export_config
    from quantfund.research.runs import resolve

    cfg = _cfg(config)
    try:
        v = Production(cfg.state_dir).rollback(by, reason)
    except ProductionError as e:
        con.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    con.print(f"[bold]production v{v['version']}[/bold]: rolled back from v{v['rolled_back_from']} to the run of "
              f"v{v['restores']} ({v['run_id']})")
    if config_out:
        con.print(f"config written to {export_config(resolve(runs, v['run_id']), config_out)}")
    if v["config_hash"] != cfg.config_hash():
        con.print("[yellow]run-daily stays halted until the config file and the approval match this version "
                  f"(config hash {v['config_hash']}); use --config-out to restore its config[/yellow]")


@app.command("production-show")
def production_show(config: str = typer.Option(None)):
    """The current production version and its full history."""
    from quantfund.live.production import Production

    cfg = _cfg(config)
    vs = Production(cfg.state_dir).versions()
    if not vs:
        con.print(f"no production version in {cfg.state_dir}")
        return
    for v in vs:
        extra = f" (restores v{v['restores']})" if v["kind"] == "rollback" else ""
        con.print(f"v{v['version']} {v['kind']}{extra}: run {v['run_id']} · config {v['config_hash']} · "
                  f"by {v['by']} at {v['at'][:19]} · {v['reason']}")
    cur = vs[-1]
    match = "matches" if cur["config_hash"] == cfg.config_hash() else "[red]does NOT match[/red]"
    con.print(f"\n[bold]current: v{cur['version']}[/bold] · the config file {match} it")


def _venue(cfg):
    from quantfund.execution.venues.factory import make_broker

    b = make_broker(cfg)
    if b is None:
        raise typer.BadParameter("this config has no execution.venue (it uses the paper/shadow venue)")
    return b


@app.command("venue-check")
def venue_check(config: str = typer.Option(...)):
    """Read-only broker check: identity, environment, account in USD, mapped positions, open orders, today's fills."""
    from quantfund.execution.venues.base import ny_session, session_bounds_utc

    from quantfund.ops.status import write_venue_status

    cfg = _cfg(config)
    b = _venue(cfg)
    try:
        b.connect()
        a = b.account()
    except Exception as e:
        write_venue_status(cfg.state_dir, False, f"{type(e).__name__}: {e}")
        raise
    write_venue_status(cfg.state_dir, True, f"{b.venue} {b.mode.value} connected · NAV {a.nav:,.0f} USD")
    try:
        con.print(f"[bold]{b.venue}[/bold] {b.mode.value} · account {b.account_id} · identity checks passed")
        con.print(f"NAV {a.nav:,.2f} USD · cash {a.cash:,.2f} · buying power {a.buying_power:,.2f}")
        con.print(f"positions: {b.positions() or 'none'}")
        con.print(f"open orders: {[(o.client_order_id, o.symbol, o.signed_qty, o.state) for o in b.open_orders()]}")
        start, _ = session_bounds_utc(ny_session(b.clock()))
        con.print(f"fills today: {[(f.client_order_id, f.symbol, f.qty, f.price) for f in b.fills(since=start)]}")
        con.print(f"capabilities: {sorted(c.value for c in b.capabilities())} · open_style {b.open_style}")
    finally:
        b.disconnect()


@app.command("market-snapshot")
def market_snapshot(store: str = "data_store", market: str = "configs/market.yaml",
                    dashboard_state: str = "state/dashboard"):
    """Fetch the market desk's data (prices, news, unusual volume and options, Finviz screens) into the store
    (SPEC-21 §21.1). The dashboard only reads what this writes."""
    from quantfund.dashboard.controls import Watchlist
    from quantfund.data.market import MarketConfig, YahooSources, snapshot
    from quantfund.data.store import ParquetStore

    rep = snapshot(ParquetStore(store), MarketConfig.load(market), YahooSources(),
                   Watchlist(dashboard_state).symbols())
    for name, v in rep["written"].items():
        n_err = len(rep["errors"].get(name, []))
        con.print(f"  {name}: v{v}" + (f" · {n_err} symbol error(s)" if n_err else ""))
    con.print(f"market snapshot at {rep['fetched_at'][:19]} UTC")


@app.command("status-check")
def status_check(root: str = ".", out: str = "state/system_status.json"):
    """One cheap request per configured data provider and a connection check per configured broker; results go to
    state/system_status.json for the Status page (SPEC-21 §21.3)."""
    import os

    from quantfund.ops.jobs import load_dotenv
    from quantfund.ops.status import default_probes, run_checks

    r = Path(root)
    env = {**load_dotenv(r / ".env"), **os.environ}
    from quantfund.dashboard.data import discover_configs

    cs = discover_configs(r / "configs")
    doc = run_checks(default_probes(r, cs, env), r / out, env)
    for x in doc["results"]:
        con.print(f"  {'OK  ' if x['ok'] else 'FAIL'} {x['name']}: {x['detail']} ({x['latency_ms']:.0f} ms)")
    if not all(x["ok"] for x in doc["results"]):
        raise typer.Exit(1)


@app.command("venue-qualify")
def venue_qualify(config: str = typer.Option(...), symbols: str = typer.Option(None, help="comma-separated; default: "
                                                                                         "the config's data.symbols")):
    """Map strategy symbols to the venue's instruments (exactly one USD stock or ETF, multiplier 1) and save the map."""
    from quantfund.execution.broker import BrokerRejected

    cfg = _cfg(config)
    b = _venue(cfg)
    syms = [s.strip() for s in (symbols.split(",") if symbols else cfg.data.symbols) if s.strip()]
    if not syms:
        raise typer.BadParameter("no symbols: pass --symbols or set data.symbols")
    b.connect()
    bad = 0
    try:
        for s in syms:
            try:
                i = b.map.resolve(s, b.transport)
                con.print(f"  {s}: {i.venue_id} {i.sec_type} {i.currency} tick {i.min_tick or 'default'} "
                          f"shortable {i.shortable}")
            except BrokerRejected as e:
                bad += 1
                con.print(f"  [red]{e}[/red]")
    finally:
        b.disconnect()
    con.print(f"{len(syms) - bad} mapped, {bad} refused · saved to {cfg.state_dir}/venue_instruments.json")
    if bad:
        raise typer.Exit(1)


@app.command("venue-reconcile")
def venue_reconcile(config: str = typer.Option(...), date: str = typer.Option(None, help="NYSE session (default: the "
                                                                                       "previous session)")):
    """End-of-day check of the venue's own record against our journal (IB: Flex statement). Breaks are journalled as
    recon_break and alerted; exit 1 if any."""
    import os

    from quantfund.core.calendar import previous_session
    from quantfund.core.notify import Notifier
    from quantfund.execution.venues.base import ny_session
    from quantfund.execution.venues.reconcile import FlexClient, eod_breaks, flex_fills, flex_positions, session_window
    from quantfund.live.runner import StateStore

    cfg = _cfg(config)
    b = _venue(cfg)
    session = date or str(previous_session(ny_session(b.clock())).date())
    start, end = session_window(session)
    state = StateStore(cfg.state_dir)
    jf = [e["payload"] for e in state.journal.events("fill") if start <= e["payload"]["time"] < end]
    if cfg.execution.venue.broker == "ib":
        xml = FlexClient(os.environ.get("QF_IB_FLEX_TOKEN", ""), os.environ.get("QF_IB_FLEX_QUERY", "")).download()
        raw = Path(cfg.state_dir) / "venue_eod" / f"ib_flex_{session}.xml"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(xml)
        vf, vp = flex_fills(xml, session), flex_positions(xml)
    else:
        b.connect()
        try:
            vf = [f for f in b.fills(since=start) if f.time < end]
            vp = b.positions()
        finally:
            b.disconnect()
    breaks = eod_breaks(vf, jf, vp, state.snapshot())
    if breaks:
        state.journal.append("recon_break", as_of=session, summary=f"{len(breaks)} end-of-day break(s) vs {b.venue}",
                             breaks=breaks, source="venue-eod")
        Notifier.from_env(cfg.state_dir)("\n".join(breaks[:10]), title=f"quantfund {b.venue} reconciliation {session}",
                                         level="error")
        for x in breaks:
            con.print(f"  [red]{x}[/red]")
        raise typer.Exit(1)
    con.print(f"{b.venue} {session}: {len(vf)} venue fills, {len(jf)} journal fills, positions match · clean")


def _job_runner(root: str, jobs: str):
    import os

    from quantfund.core.notify import Notifier
    from quantfund.ops.jobs import JobRunner, load_dotenv, load_jobs, subprocess_executor

    r = Path(root).resolve()
    names = {c.name or c.callback.__name__.replace("_", "-") for c in app.registered_commands}
    env = load_dotenv(r / ".env")
    return JobRunner(r, load_jobs(r / jobs, names), subprocess_executor(r),
                     Notifier.from_env(r / "state", {**os.environ, **env}), env=env)


@app.command("job-run")
def job_run(name: str = typer.Argument(..., help="job name in the job file"), root: str = ".",
            jobs: str = "configs/jobs.yaml", force: bool = typer.Option(False, help="ignore the day and `after` rules"),
            dry_run: bool = typer.Option(False, help="print the plan, run nothing")):
    """Run one scheduled job now: its steps in order, with retries, timeouts, logs and a notification (SPEC-19 §19.3)."""
    jr = _job_runner(root, jobs)
    if name not in jr.jobs:
        raise typer.BadParameter(f"unknown job '{name}'; jobs: {sorted(jr.jobs)}")
    rec = jr.run(name, force=force, dry_run=dry_run)
    if dry_run:
        for st in rec["plan"]:
            con.print(f"  {st['step']}: quantfund {st['cmd']}" + (f"   (needs {st['needs']})" if st["needs"] else ""))
        return
    con.print(f"[bold]{name}: {rec['status']}[/bold]" + (f" — {rec['reason']}" if rec.get("reason") else ""))
    for k, v in (rec.get("steps") or {}).items():
        con.print(f"  {k}: {v['status']} (attempts {v['attempts']}, {v['duration']:.1f}s)")
    if rec["status"] not in ("success", "skipped"):
        raise typer.Exit(1)


@app.command("job-tick")
def job_tick(root: str = ".", jobs: str = "configs/jobs.yaml"):
    """Run every enabled job that is due now in its own time zone (what the launchd agent calls)."""
    jr = _job_runner(root, jobs)
    recs = jr.tick()
    for rec in recs:
        con.print(f"{rec['job']}: {rec['status']}")
    if any(r["status"] in ("failed", "partial") for r in recs):
        raise typer.Exit(1)


@app.command("job-status")
def job_status(root: str = ".", jobs: str = "configs/jobs.yaml"):
    """Last run of each job, and jobs that are stale (no success by their expected time)."""
    from rich.table import Table

    jr = _job_runner(root, jobs)
    last = {}
    for r in jr.records():
        last[r["job"]] = r
    stale = set(jr.stale())
    t = Table("job", "enabled", "schedule", "last run", "status", "stale")
    for name, j in jr.jobs.items():
        r = last.get(name, {})
        t.add_row(name, "yes" if j.enabled else "no", f"{j.days} {j.time} {j.tz}", r.get("started_at", "—")[:19],
                  r.get("status", "—"), "[red]STALE[/red]" if name in stale else "")
    con.print(t)
    if stale:
        raise typer.Exit(1)


@app.command("job-install")
def job_install(root: str = ".", interval: int = typer.Option(300, help="seconds between ticks"),
                write: bool = typer.Option(False, help="write ~/Library/LaunchAgents/com.quantfund.jobs.plist")):
    """Print (or with --write, save) the macOS launchd agent that runs job-tick; you load it yourself."""
    import sys

    from quantfund.ops.jobs import LABEL, launchd_plist

    program = Path(sys.executable).parent / "quantfund"
    plist = launchd_plist(Path(root).resolve(), program, interval)
    if not write:
        typer.echo(plist + "<!-- not written; re-run with --write to save it to ~/Library/LaunchAgents -->")
        return
    dest = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(plist)
    typer.echo(f"wrote {dest}\nload it with:\n  launchctl bootstrap gui/$(id -u) '{dest}'\n"
               f"unload with:\n  launchctl bootout gui/$(id -u)/{LABEL}")


@app.command("notify-test")
def notify_test(state: str = "state", message: str = "quantfund test notification"):
    """Send a test message on every configured channel (QF_NOTIFY, QF_NOTIFY_WEBHOOK)."""
    from quantfund.core.notify import Notifier

    n = Notifier.from_env(state)
    failed = n(message)
    con.print(f"channels: {', '.join(n.channels)}" + (f"  · failed: {n.failures}" if failed else "  · all delivered"))
    if failed:
        raise typer.Exit(1)


@app.command("ops-backup")
def ops_backup(root: str = ".", dest: str = "backups", store: str = "data_store", keep: int = 14):
    """Checksummed backup of state/, research/, the runs index and the latest store versions; keeps the newest N."""
    from quantfund.ops.housekeeping import backup

    rep = backup(root, dest, store, keep)
    con.print(f"backup {rep['path']}: {rep['files']} files, {rep['bytes'] / 1e6:.1f} MB, verified"
              + (f"; removed {rep['removed']}" if rep["removed"] else ""))


@app.command("ops-prune")
def ops_prune(root: str = ".", store: str = "data_store", runs: str = "runs", keep_versions: int = 10,
              log_days: int = 30, apply: bool = typer.Option(False, help="delete; without it, only list")):
    """List (or with --apply delete) old store versions, orphan run bundles and old job logs. Never evidence."""
    from quantfund.ops.housekeeping import prune, prune_plan

    plan = prune(prune_plan(root, store, runs, keep_versions, log_days), apply=apply)
    for item in plan:
        con.print(f"  {'deleted' if apply else 'would delete'} {item['kind']}: {item['path']}  ({item['reason']})")
    con.print(f"{len(plan)} item(s){'' if apply else ' — nothing deleted (use --apply)'}")


@app.command("ops-dedupe-raw")
def ops_dedupe_raw(store: str = "data_store"):
    """Hard-link identical archived raw payloads; no file is deleted."""
    from quantfund.ops.housekeeping import dedupe_raw

    rep = dedupe_raw(store)
    con.print(f"{rep['files']} raw files, {rep['linked']} linked, {rep['bytes_saved'] / 1e6:.1f} MB saved")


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
