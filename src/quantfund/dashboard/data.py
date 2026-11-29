"""Read-only data layer for the dashboard (SPEC-16 §16.1). No Streamlit import: every view is a plain function.

First principle: views are derived, never stored, and reading never writes. Journals are read without
``Journal.__init__`` (which creates directories); nothing here takes a lock, appends, or touches a broker.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from quantfund.backtest.metrics import max_drawdown, performance
from quantfund.core.config import FundConfig
from quantfund.core.persist import AtomicJSON, CorruptStateError, Journal

WINDOWS = ("1M", "3M", "6M", "YTD", "1Y", "2Y", "All")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


# ------------------------------------------------------------------ read-only file access
def read_journal(path: str | Path) -> list[dict]:
    """Validated events of a hash-chained journal, without creating anything. Missing file -> []."""
    p = Path(path)
    if not p.exists():
        return []
    j = Journal.__new__(Journal)
    j.path = p
    j.validate()
    return j.events()


def read_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    try:
        return AtomicJSON(p).read(default if default is not None else {})
    except CorruptStateError:
        raise
    except Exception:  # noqa: BLE001 — plain JSON written by older code
        return json.loads(p.read_text())


def file_mtimes(*paths: str | Path) -> tuple:
    """Cache key for memoised views: changes whenever any source file changes."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += [(str(f), f.stat().st_mtime_ns) for f in sorted(p.rglob("*")) if f.is_file()]
        elif p.exists():
            out.append((str(p), p.stat().st_mtime_ns))
    return tuple(out)


# ------------------------------------------------------------------ configs and strategies
def discover_configs(root: str | Path = "configs") -> dict[str, Path]:
    """Strategy configs: top-level YAMLs that name a ``strategy`` (prereg and agent registries excluded)."""
    out = {}
    for p in sorted(Path(root).glob("*.yaml")):
        try:
            d = yaml.safe_load(p.read_text()) or {}
        except yaml.YAMLError:
            continue
        if isinstance(d, dict) and "strategy" in d:
            out[p.stem] = p
    return out


@dataclass
class StrategyView:
    name: str
    path: Path
    cfg: FundConfig
    panel: object
    returns: pd.Series  # net daily returns (first day dropped)
    gross_returns: pd.Series
    equity: pd.Series
    weights: pd.DataFrame  # end-of-day weights, date × symbol
    positions: pd.DataFrame
    turnover: pd.Series
    scores: pd.DataFrame
    bench: pd.Series | None  # benchmark daily returns
    asset_returns: pd.DataFrame  # adjusted close-to-close
    dev_end: pd.Timestamp | None
    metrics: dict = field(default_factory=dict)


def load_strategy(path: str | Path) -> StrategyView:
    """Full-sample backtest of a config. The dev/holdout boundary is carried so every chart can mark it."""
    from quantfund.pipeline import backtest, compute_scores, compute_targets, load_panel

    path = Path(path)
    cfg = FundConfig.load(path)
    panel = load_panel(cfg)
    scores = compute_scores(panel, cfg)
    targets = compute_targets(panel, cfg, scores=scores)
    res = backtest(panel, cfg, targets)
    px = panel.field("close", adjusted=True)
    rets = px.pct_change()
    b = cfg.data.benchmark
    bench = rets[b].iloc[1:] if b in px.columns else None
    r = res.returns.iloc[1:]
    syms = [s for s in panel.symbols if s != b]
    return StrategyView(
        name=path.stem, path=path, cfg=cfg, panel=panel, returns=r, gross_returns=res.gross_returns.iloc[1:],
        equity=res.equity, weights=res.weights, positions=res.positions, turnover=res.turnover,
        scores=scores.reindex(columns=syms), bench=bench, asset_returns=rets,
        dev_end=pd.Timestamp(cfg.research.dev_end) if cfg.research.dev_end else None,
        metrics=performance(r, bench, res.turnover))


# ------------------------------------------------------------------ return analytics
def window(s: pd.Series | pd.DataFrame, name: str, end: pd.Timestamp | None = None):
    if s is None or len(s) == 0 or name == "All":
        return s
    end = end or s.index[-1]
    if name == "YTD":
        start = pd.Timestamp(year=end.year, month=1, day=1)
    else:
        n, unit = int(name[:-1]), name[-1]
        start = end - (pd.DateOffset(months=n) if unit == "M" else pd.DateOffset(years=n))
        start = start + pd.Timedelta(days=1)
    return s.loc[(s.index >= start) & (s.index <= end)]


def growth(r: pd.Series, base: float = 100.0) -> pd.Series:
    return base * (1 + r.fillna(0)).cumprod()


def drawdown(r: pd.Series) -> pd.Series:
    eq = (1 + r.fillna(0)).cumprod()
    return eq / eq.cummax() - 1


def kpis(r: pd.Series, bench: pd.Series | None = None) -> dict:
    r = r.dropna()
    out = {"total_return": float((1 + r).prod() - 1), "start": r.index[0], "end": r.index[-1]} if len(r) else {}
    out |= performance(r, bench)
    if bench is not None and len(r):
        b = bench.reindex(r.index).fillna(0)
        bp = performance(b)
        out |= {"bench_total_return": float((1 + b).prod() - 1), "bench_cagr": bp.get("cagr", np.nan),
                "bench_max_drawdown": bp.get("max_drawdown", np.nan), "bench_vol": bp.get("vol", np.nan)}
    return out


def monthly_table(r: pd.Series) -> pd.DataFrame:
    """Year × month compounded returns, plus the compounded Year column and an Avg row (mean of available)."""
    m = (1 + r.dropna()).groupby([r.dropna().index.year, r.dropna().index.month]).prod() - 1
    t = m.unstack().reindex(columns=range(1, 13))
    t.columns = list(MONTHS)
    y = (1 + r.dropna()).groupby(r.dropna().index.year).prod() - 1
    t["Year"] = y
    t.index.name = "year"
    return t.sort_index(ascending=False)


def trailing_returns(r: pd.Series, bench: pd.Series | None = None, end: pd.Timestamp | None = None) -> pd.DataFrame:
    end = end or r.index[-1]
    spans = {"Month to date": pd.Timestamp(year=end.year, month=end.month, day=1),
             "3 months": end - pd.DateOffset(months=3) + pd.Timedelta(days=1),
             "6 months": end - pd.DateOffset(months=6) + pd.Timedelta(days=1),
             "Year to date": pd.Timestamp(year=end.year, month=1, day=1),
             "1 year": end - pd.DateOffset(years=1) + pd.Timedelta(days=1)}
    rows = []
    for k, start in spans.items():
        sr = r.loc[(r.index >= start) & (r.index <= end)]
        s = float((1 + sr).prod() - 1)
        row = {"window": k, "strategy": s}
        if bench is not None:
            br = bench.loc[(bench.index >= start) & (bench.index <= end)]
            row["benchmark"] = float((1 + br).prod() - 1)
            row["gap_pp"] = (s - row["benchmark"]) * 100
        rows.append(row)
    return pd.DataFrame(rows).set_index("window")


def rolling_vol(r: pd.Series, n: int = 63) -> pd.Series:
    return r.rolling(n).std() * np.sqrt(252)


def _pct_of_last(x: pd.Series) -> float:
    x = x.dropna()
    return float((x <= x.iloc[-1]).mean() * 100) if len(x) else np.nan


def risk_score(r: pd.Series, bench: pd.Series | None = None, n: int = 63) -> dict:
    """0 (less adverse pressure) .. 100 (more): mean of three percentiles of today within the strategy's own history
    — drawdown depth, 63-session vol vs its median, 63-session underperformance vs the benchmark."""
    dd_depth = -drawdown(r)
    vol = rolling_vol(r, n)
    comps = {"drawdown": _pct_of_last(dd_depth), "volatility": _pct_of_last(vol / vol.median())}
    if bench is not None:
        b = bench.reindex(r.index).fillna(0)
        rel = -((1 + r).rolling(n).apply(np.prod, raw=True) - (1 + b).rolling(n).apply(np.prod, raw=True))
        comps["relative"] = _pct_of_last(rel)
    vals = [v for v in comps.values() if np.isfinite(v)]
    score = float(np.mean(vals)) if vals else np.nan
    label = "Low" if score < 25 else "Moderate" if score < 50 else "Elevated" if score < 75 else "High"
    return {"score": score, "label": label, "components": comps}


# ------------------------------------------------------------------ holdings and signals
def rank_pct(scores: pd.DataFrame) -> pd.DataFrame:
    return scores.rank(axis=1, pct=True)


def rank_heatmap(scores: pd.DataFrame, top: int = 10, freq: str = "ME") -> pd.DataFrame:
    """Monthly rank percentile of today's top names (rows: symbol by latest rank; columns: month-end)."""
    rp = rank_pct(scores).resample(freq).last().dropna(how="all")
    if rp.empty:
        return rp.T
    last = rp.iloc[-1].dropna().sort_values(ascending=False)
    return rp[last.index[:top]].T


def rank_movers(scores: pd.DataFrame, n: int = 10, freq: str = "ME") -> pd.DataFrame:
    """Each symbol's largest single-interval move in rank position; the n biggest risers and fallers."""
    rk = scores.resample(freq).last().dropna(how="all").rank(axis=1, ascending=False)
    d = -rk.diff()  # positive = improved (moved toward rank 1)
    if d.dropna(how="all").empty:
        return pd.DataFrame(columns=["move", "date"])
    idx = d.abs().idxmax()
    rows = [{"symbol": s, "move": float(d.at[t, s]), "date": t} for s, t in idx.dropna().items() if np.isfinite(d.at[t, s])]
    df = pd.DataFrame(rows).set_index("symbol")
    up = df[df["move"] > 0].nlargest(n // 2, "move")
    down = df[df["move"] < 0].nsmallest(n - len(up), "move")
    return pd.concat([down, up]).sort_values("move")


def day_contributions(view: StrategyView, day) -> pd.DataFrame:
    """Per-asset contribution on ``day``: previous close weight × close-to-close return (a holdings-based estimate
    of the gross return; trades executed at the open change it slightly)."""
    day = pd.Timestamp(day)
    dates = view.weights.index
    pos = dates.get_loc(day)
    if pos == 0:
        return pd.DataFrame(columns=["return", "weight", "contrib_pp"])
    w = view.weights.iloc[pos - 1]
    w = w[w.abs() > 1e-12]
    r = view.asset_returns.loc[day].reindex(w.index).fillna(0.0)
    df = pd.DataFrame({"return": r, "weight": w, "contrib_pp": w * r * 100})
    return df.sort_values("contrib_pp", ascending=False)


def latest_holdings(view: StrategyView) -> pd.DataFrame:
    w = view.weights.iloc[-1]
    w = w[w.abs() > 1e-9]
    df = pd.DataFrame({"weight": w})
    df["side"] = np.where(df["weight"] > 0, "long", "short")
    rp = rank_pct(view.scores).iloc[-1].reindex(df.index)
    df["rank_pct"] = rp
    return df.sort_values("weight", ascending=False)


def sector_exposure(view: StrategyView) -> pd.DataFrame:
    """Latest long / short / net weight by the point-in-time sector known on that date."""
    h = latest_holdings(view)
    ref, sm = getattr(view.panel, "reference", None), getattr(view.panel, "secmaster", None)
    t = view.weights.index[-1]
    if ref is not None and len(h):
        sec = ref.value_on("sector", pd.DatetimeIndex([t])).iloc[-1]
        ent = {s: (sm.resolve("ticker", s, t) if sm is not None else s) for s in h.index}
        h["sector"] = [sec.get(ent[s], "Unclassified") if ent[s] else "Unclassified" for s in h.index]
    else:
        h["sector"] = "Unclassified"
    g = h.groupby("sector")["weight"]
    out = pd.DataFrame({"long": g.apply(lambda x: x[x > 0].sum()), "short": g.apply(lambda x: x[x < 0].sum()),
                        "net": g.sum(), "names": g.size()})
    return out.sort_values("net", ascending=False)


# ------------------------------------------------------------------ research ledger
def ledger_frame(path: str | Path) -> pd.DataFrame:
    rows = []
    for e in read_journal(path):
        if e["event"] != "trial":
            continue
        t = e["payload"]
        m = t.get("metrics", {})
        cfg = t.get("config", {})
        row = {"family": t["family"], "trial_id": t["trial_id"], "created_at": pd.Timestamp(t["created_at"]),
               "strategy": cfg.get("strategy"), "decision": t.get("decision"), "evidence": t.get("evidence"),
               "exploratory": bool(t.get("exploratory")), "config_hash": t.get("config_hash"),
               "window_start": (t.get("eval_window") or [None, None])[0],
               "window_end": (t.get("eval_window") or [None, None])[1],
               "sharpe": m.get("sharpe"), "cagr": m.get("cagr"), "max_drawdown": m.get("max_drawdown"),
               "annual_turnover": m.get("annual_turnover"), "hypothesis": t.get("hypothesis", "")}
        for k, v in (cfg.get("params") or {}).items():
            if isinstance(v, (int, float, str, bool)):
                row[f"p.{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def ledger_returns(path: str | Path, trial_id: str) -> pd.Series | None:
    f = Path(path).parent / (Path(path).stem + "_returns") / f"{trial_id}.parquet"
    return pd.read_parquet(f)["r"] if f.exists() else None


def lifecycle_states(lifecycle_dir: str | Path) -> dict[str, dict]:
    """Family -> {state, lock, holdout} from the lifecycle journal (same rules as Lifecycle.state)."""
    out: dict[str, dict] = {}
    for e in read_journal(Path(lifecycle_dir) / "lifecycle.jsonl"):
        p = e["payload"]
        fam = p.get("family")
        if fam is None:
            continue
        d = out.setdefault(fam, {"state": "DEVELOPMENT"})
        if e["event"] == "locked":
            d["state"], d["lock"] = "LOCKED", p.get("lock")
        elif e["event"] == "holdout_started":
            d["state"] = "HOLDOUT_FAILED"  # consumed until completed
        elif e["event"] == "holdout_completed":
            d["state"] = "HOLDOUT_PASSED" if p.get("passed") else "HOLDOUT_FAILED"
            d["holdout"] = p
    return out


def family_summary(df: pd.DataFrame, lifecycle: dict | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    dev = df[df["evidence"] != "holdout"]
    g = dev.groupby("family")
    out = pd.DataFrame({
        "trials": g.size(), "best_sharpe": g["sharpe"].max(), "median_sharpe": g["sharpe"].median(),
        "first_sharpe": g.apply(lambda x: x.sort_values("created_at")["sharpe"].iloc[0], include_groups=False),
        "latest_sharpe": g.apply(lambda x: x.sort_values("created_at")["sharpe"].iloc[-1], include_groups=False),
        "window_start": g["window_start"].min(), "window_end": g["window_end"].max(),
        "updated": g["created_at"].max(), "strategies": g["strategy"].apply(lambda s: ", ".join(sorted(set(s)))),
    })
    lc = lifecycle or {}
    out["lifecycle"] = [lc.get(f, {}).get("state", "DEVELOPMENT") for f in out.index]
    hold = df[df["evidence"] == "holdout"].groupby("family")["sharpe"].last()
    out["holdout_sharpe"] = hold.reindex(out.index)
    return out


def parameter_response(df: pd.DataFrame, param: str, metric: str = "sharpe", bins: int = 8) -> dict:
    d = df[[param, metric]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 2 or d[param].nunique() < 2:
        return {"points": d, "binned": pd.DataFrame(columns=["x", "median"]), "spearman": np.nan,
                "best": d.loc[d[metric].idxmax(), param] if len(d) else np.nan}
    rho = float(stats.spearmanr(d[param], d[metric]).statistic)
    nb = min(bins, d[param].nunique())
    cut = pd.qcut(d[param], nb, duplicates="drop") if d[param].nunique() > nb else d[param]
    b = d.groupby(cut, observed=True).agg(x=(param, "median"), median=(metric, "median")).reset_index(drop=True)
    best_bin = b.loc[b["median"].idxmax(), "x"]
    return {"points": d, "binned": b, "spearman": rho, "best": best_bin}


# ------------------------------------------------------------------ accounts (state directories)
def account_summary(cfg: FundConfig) -> dict:
    root = Path(cfg.state_dir)
    out: dict = {"state_dir": str(root), "strategy": cfg.strategy, "version": cfg.version, "exists": root.exists(),
                 "errors": []}
    try:
        ev = read_journal(root / "journal.jsonl")
    except CorruptStateError as e:
        ev, out["errors"] = [], [f"journal: {e}"]
    eq = pd.Series({pd.Timestamp(e["payload"]["as_of"]): e["payload"]["nav_after"] for e in ev
                    if e["event"] == "run_completed"}, dtype=float).sort_index()
    out["equity"] = eq
    out["nav"] = float(eq.iloc[-1]) if len(eq) else None
    out["initial"] = cfg.initial_capital
    if len(eq) >= 2:
        r = eq.pct_change().dropna()
        out |= {"pnl": float(eq.iloc[-1] - eq.iloc[0]), "ret": float(eq.iloc[-1] / eq.iloc[0] - 1),
                "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
                "max_dd": max_drawdown(r), "first": eq.index[0], "last": eq.index[-1]}
    closed = {e["payload"]["coid"] for e in ev if e["event"] == "order_closed"}  # same rule as the brief
    out["working_orders"] = len({e["payload"]["coid"] for e in ev if e["event"] == "order_submitted"} - closed)
    out["halted_runs"] = [e["payload"] for e in ev if e["event"] in ("run_halted",)][-5:]
    try:
        book = AtomicJSON(root / "book.json").load() if (root / "book.json").exists() else None
    except CorruptStateError as e:
        book, out["errors"] = None, out["errors"] + [f"book: {e}"]
    out["positions"] = (book[0].get("positions") if book else None) or {}
    try:
        ks = read_json(root / "killswitch.json", {"level": 0, "reason": "", "since": None})
    except CorruptStateError as e:
        ks, out["errors"] = {"level": 4, "reason": f"latch unreadable: {e}"}, out["errors"] + [str(e)]
    from quantfund.risk.killswitch import KillLevel

    ks["level_name"] = KillLevel(ks.get("level", 0)).name
    out["kill"] = ks
    out["halt"] = (root / "HALT").read_text().strip() if (root / "HALT").exists() else None
    appr = None
    try:
        for e in read_journal(root / "approvals.jsonl"):
            appr = e["payload"]["approval"] if e["event"] == "approval_granted" else None
    except CorruptStateError as e:
        out["errors"].append(f"approvals: {e}")
    out["approval"] = appr
    decisions = []
    if (root / "decisions.jsonl").exists():
        for line in (root / "decisions.jsonl").read_text().splitlines()[-30:]:
            try:
                decisions.append(json.loads(line))
            except ValueError:
                continue
    out["decisions"] = decisions
    try:
        out["audit"] = [e for e in read_journal(root / "control_audit.jsonl")][-50:]
    except CorruptStateError as e:
        out["audit"], out["errors"] = [], out["errors"] + [f"control audit: {e}"]
    return out


def unique_accounts(configs: dict[str, Path]) -> dict[str, tuple[str, FundConfig]]:
    """state_dir -> (config name, cfg); several configs may share one state directory."""
    out = {}
    for name, p in configs.items():
        cfg = FundConfig.load(p)
        out.setdefault(cfg.state_dir, (name, cfg))
    return out


# ------------------------------------------------------------------ runs, production, jobs (SPEC-19 §19.6)
def production_state(state_dir: str | Path) -> dict:
    """The production pointer of one state folder: every version and the current one (read-only)."""
    out = {"versions": [], "current": None, "error": None}
    try:
        out["versions"] = [e["payload"] for e in read_journal(Path(state_dir) / "production.jsonl")
                           if e["event"] == "version"]
    except CorruptStateError as e:
        out["error"] = f"production journal: {e}"
    out["current"] = out["versions"][-1] if out["versions"] else None
    return out


def runs_frame(runs_dir: str | Path, strategy: str | None = None) -> pd.DataFrame:
    """Run bundles from ``runs/index.jsonl``, newest first (only bundles whose folder still exists)."""
    from quantfund.research.runs import index

    root = Path(runs_dir)
    rows = [r for r in index(root) if (root / r["run_id"]).is_dir() and (strategy is None or r["strategy"] == strategy)]
    return pd.DataFrame(rows[::-1])


def run_snapshot(runs_dir: str | Path, state_dir: str | Path, strategy: str) -> dict | None:
    """The headline numbers of the production version's bundle or, with none, the strategy's latest bundle. Every
    number comes from the bundle's own metrics.json and returns.parquet (recorded evidence, not a recomputation)."""
    from quantfund.research.runs import resolve

    prod = production_state(state_dir)["current"]
    root = Path(runs_dir)
    run_id, source = None, "latest run"
    if prod is not None and (root / prod["run_id"]).is_dir():
        run_id, source = prod["run_id"], f"production v{prod['version']}"
    else:
        rf = runs_frame(root, strategy)
        if rf.empty:
            return None
        run_id = rf.iloc[0]["run_id"]
    p = resolve(root, run_id)
    man = json.loads((p / "manifest.json").read_text())
    mx = json.loads((p / "metrics.json").read_text())
    ret = pd.read_parquet(p / "returns.parquet")
    has_b = ret["benchmark"].notna().any()
    bench = mx.get("benchmark") or {}
    return {
        "source": source, "run_id": run_id, "path": p, "manifest": man, "metrics": mx, "production": prod,
        "production_missing_bundle": prod is not None and source == "latest run",
        "total_return": float((1 + ret["portfolio"]).prod() - 1),
        "bench_total_return": float((1 + ret["benchmark"].fillna(0)).prod() - 1) if has_b else None,
        "cagr": mx["net"].get("cagr"), "bench_cagr": bench.get("cagr"),
        "max_drawdown": mx["net"].get("max_drawdown"), "bench_max_drawdown": bench.get("max_drawdown"),
        "sharpe": mx["net"].get("sharpe"), "bench_sharpe": bench.get("sharpe"),
        "returns": ret,
    }


def jobs_status(root: str | Path, jobs_file: str = "configs/jobs.yaml") -> dict:
    """Each job's last run, per-step results and whether it is stale (read-only: nothing is run or locked)."""
    from quantfund.ops.jobs import JobRunner, load_jobs

    root = Path(root)
    if not (root / jobs_file).exists():
        return {"jobs": [], "error": f"no job file at {jobs_file}"}
    try:
        jr = JobRunner(root, load_jobs(root / jobs_file), executor=lambda *a: (1, "read-only"))
        recs, stale = jr.records(), set(jr.stale())
    except Exception as e:  # noqa: BLE001 — a broken job file or journal is shown, not raised
        return {"jobs": [], "error": str(e)}
    last: dict[str, dict] = {}
    for r in recs:
        last[r["job"]] = r
    rows = []
    for name, j in jr.jobs.items():
        r = last.get(name, {})
        rows.append({"job": name, "enabled": j.enabled, "schedule": f"{j.days} {j.time} {j.tz}",
                     "expect_by": j.expect_by or "", "last_run": r.get("started_at", "")[:19],
                     "status": r.get("status", "never run"), "stale": name in stale, "run_id": r.get("run_id"),
                     "reason": r.get("reason", ""), "steps": r.get("steps") or {}})
    return {"jobs": rows, "error": None, "history": recs[::-1][:50]}


def job_log(root: str | Path, run_id: str, step: str) -> str:
    p = Path(root) / "state" / "jobs" / run_id / f"{step}.log"
    return p.read_text() if p.exists() else ""


# ------------------------------------------------------------------ market desk (SPEC-21 §21.1–21.2)
def store_latest(store_root: str | Path, name: str) -> tuple[pd.DataFrame, dict]:
    """Latest version of a store dataset and its metadata, read without creating anything. Missing -> empty."""
    d = Path(store_root) / name
    vs = sorted((int(p.name[2:]), p) for p in d.glob("v=*") if p.name[2:].isdigit()) if d.is_dir() else []
    if not vs:
        return pd.DataFrame(), {}
    p = vs[-1][1]
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
    return pd.read_parquet(p / "data.parquet"), meta


def market_close(store_root: str | Path) -> pd.DataFrame:
    px, _ = store_latest(store_root, "market_prices")
    if px.empty:
        return pd.DataFrame()
    return px.pivot_table(index="date", columns="symbol", values="close").sort_index()


def perf_table(close: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Last price and 1D / 1W / 1M / 3M / YTD / 1Y returns for each symbol present (each on its own calendar)."""
    rows = []
    for sym, label in names.items():
        if close.empty or sym not in close.columns:
            continue
        s = close[sym].dropna()
        if len(s) < 2:
            continue
        last, d = float(s.iloc[-1]), s.index[-1]

        def back(days: int) -> float:
            prior = s[s.index <= d - pd.Timedelta(days=days)]
            return last / float(prior.iloc[-1]) - 1 if len(prior) else np.nan

        ytd = s[s.index < pd.Timestamp(d.year, 1, 1)]
        rows.append({"symbol": sym, "name": label, "last": last, "1D": last / float(s.iloc[-2]) - 1, "1W": back(7),
                     "1M": back(30), "3M": back(91), "YTD": last / float(ytd.iloc[-1]) - 1 if len(ytd) else np.nan,
                     "1Y": back(365), "as_of": d})
    return pd.DataFrame(rows)


def heatmap_frame(close: pd.DataFrame, sectors: dict[str, str]) -> pd.DataFrame:
    """Day return per scan symbol with its sector (for the treemap)."""
    t = perf_table(close, {s: s for s in sectors})
    if t.empty:
        return t
    t["sector"] = t["symbol"].map(sectors)
    return t[["symbol", "sector", "last", "1D", "1M"]]


def smart_money(store_root: str | Path, n: int = 15) -> dict[str, pd.DataFrame]:
    """Latest insider open-market buys, Congress trades, 13D/G filings and 13F positions from the store."""
    out = {}
    f4, _ = store_latest(store_root, "form4")
    if len(f4):
        buys = f4[(f4["code"] == "P") & (f4["acquired"].astype(bool))] if "acquired" in f4 else f4[f4["code"] == "P"]
        out["insider_buys"] = buys.sort_values("available_at", ascending=False).head(n)[
            [c for c in ("entity", "owner", "date", "shares", "price", "value", "plan", "available_at") if c in buys]]
    cg, _ = store_latest(store_root, "congress")
    if len(cg):
        out["congress"] = cg.sort_values("available_at", ascending=False).head(n)[
            [c for c in ("member", "exch_ticker", "asset", "type", "tx_date", "amount_low", "amount_high",
                         "available_at") if c in cg]]
    bo, _ = store_latest(store_root, "beneficial_ownership")
    if len(bo):
        out["13d_13g"] = bo.sort_values("available_at", ascending=False).head(n)[
            [c for c in ("entity", "filer_name", "kind", "pct", "shares", "event_date", "available_at") if c in bo]]
    h, _ = store_latest(store_root, "holdings13f")
    if len(h):
        last = h[h["period_end"] == h["period_end"].max()] if "period_end" in h else h
        out["13f"] = last.sort_values("value", ascending=False).head(n)[
            [c for c in ("filer", "cusip", "put_call", "shares", "value", "period_end") if c in last]]
    return out


# ------------------------------------------------------------------ broker accounts (SPEC-21 §21.4)
def rolling_beta(r: pd.Series, bench: pd.Series, window: int = 63, min_periods: int = 20) -> pd.Series:
    """AC-21.4.1: cov(r, b) / var(b) over a trailing window."""
    df = pd.concat([r.rename("r"), bench.rename("b")], axis=1).dropna()
    if df.empty:
        return pd.Series(dtype=float)
    cov = df["r"].rolling(window, min_periods=min_periods).cov(df["b"])
    return (cov / df["b"].rolling(window, min_periods=min_periods).var()).rename("beta")


def equity_metrics(eq: pd.Series) -> dict:
    if len(eq) < 2:
        return {"nav": float(eq.iloc[-1]) if len(eq) else None}
    r = eq.pct_change().dropna()
    dd = eq / eq.cummax() - 1
    return {"nav": float(eq.iloc[-1]), "gain": float(eq.iloc[-1] - eq.iloc[0]), "return": float(eq.iloc[-1] / eq.iloc[0] - 1),
            "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
            "max_dd": float(dd.min()), "current_dd": float(dd.iloc[-1]), "sessions": len(eq),
            "first": eq.index[0], "last": eq.index[-1]}


def account_overview(configs: dict[str, Path], bench_close: pd.Series | None = None) -> dict:
    """Per broker account (state folder): broker, mode, metrics, equity; plus a combined NAV row."""
    rows, eqs = [], {}
    for sd, (name, cfg) in unique_accounts(configs).items():
        a = account_summary(cfg)
        v = cfg.execution.venue
        broker = v.broker if v else "paper (built-in)"
        mode = v.mode if v else (a["approval"] or {}).get("stage", "paper")
        m = equity_metrics(a["equity"])
        eqs[sd] = a["equity"]
        rows.append({"account": sd, "config": name, "broker": broker, "mode": mode, **m,
                     "kill": a["kill"]["level_name"], "halt": bool(a["halt"])})
    combined = pd.DataFrame(eqs).sort_index().ffill().sum(axis=1, min_count=1) if eqs and any(len(e) for e in
                                                                                               eqs.values()) else \
        pd.Series(dtype=float)
    betas = {}
    if bench_close is not None and len(bench_close):
        b = bench_close.pct_change()
        for sd, e in list(eqs.items()) + [("combined", combined)]:
            if len(e) > 20:
                betas[sd] = rolling_beta(e.pct_change(), b.reindex(e.index))
    return {"rows": pd.DataFrame(rows), "equity": eqs, "combined": combined, "combined_metrics":
            equity_metrics(combined.dropna()) if len(combined) else {}, "beta": betas}


# ------------------------------------------------------------------ strategy overview (SPEC-21 §21.5)
def strategy_overview(configs: dict[str, Path], runs_dir: str | Path = "runs") -> pd.DataFrame:
    """AC-21.5.1: one row per config with its stage (live / paper / backtest) and its best available evidence."""
    from quantfund.research.runs import index as runs_index

    bundles = {}
    for r in runs_index(runs_dir):
        bundles[r["strategy"]] = r  # the index is append-only: the last one per strategy is the latest
    rows = []
    for name, p in configs.items():
        cfg = FundConfig.load(p)
        a = account_summary(cfg)
        v = cfg.execution.venue
        prod = production_state(cfg.state_dir)["current"]
        runs = len(a["equity"])
        if v is not None and v.mode == "live" and prod is not None:
            stage = "live"
        elif runs:
            stage = "paper"
        else:
            stage = "backtest"
        m = equity_metrics(a["equity"]) if runs >= 2 else {}
        b = bundles.get(cfg.strategy, {})
        rows.append({"config": name, "strategy": cfg.strategy, "stage": stage,
                     "broker": v.broker if v else "paper (built-in)", "sessions": runs,
                     "nav": m.get("nav", np.nan), "return": m.get("return", np.nan),
                     "sharpe": m.get("sharpe", np.nan), "max_dd": m.get("max_dd", np.nan),
                     "backtest_sharpe": b.get("sharpe", np.nan), "backtest_cagr": b.get("cagr", np.nan),
                     "backtest_max_dd": b.get("max_drawdown", np.nan),
                     "last_run": a["equity"].index[-1].date().isoformat() if runs else "—",
                     "production": f"v{prod['version']}" if prod else "—", "latest_bundle": b.get("run_id") or "—"})
    df = pd.DataFrame(rows)
    num = ["nav", "return", "sharpe", "max_dd", "backtest_sharpe", "backtest_cagr", "backtest_max_dd"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    return df
