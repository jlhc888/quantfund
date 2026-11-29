"""Immutable run bundles (SPEC-19 §19.1).

Every backtest writes ``runs/<run_id>/``: the config, data hash and code revision that produced it, and everything
needed to explain and re-render the result (returns, weights, rankings, trades, factor diagnostics, metrics, tear
sheets). A bundle is written to a temporary folder and renamed into place, so a crash never leaves half a bundle,
and it is never edited afterwards. The ledger trial carries the ``run_id``.

``run_id = <UTC yyyymmddThhmmss>-<spec hash[:8]>``; the spec hash covers config hash, data hash and code revision,
so the same inputs always give the same spec hash.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quantfund.backtest.metrics import performance
from quantfund.core.hashing import stable_hash
from quantfund.core.persist import atomic_write_text

BUNDLE_FILES = ("manifest.json", "metrics.json", "returns.parquet", "weights.parquet", "weights_latest.csv",
                "rankings_latest.csv", "trades.parquet", "contributions.csv", "tearsheet.md",
                "returns_tear_sheet.html", "factor_tear_sheet.html", "transactions_tear_sheet.html", "plotly.min.js")
FACTOR_FILES = ("factor.parquet", "factor_summary.json")  # only when scores were given
INDEX = "index.jsonl"
HEADLINE = ("cagr", "sharpe", "sortino", "max_drawdown", "calmar", "annual_turnover")


def _now() -> datetime:
    return datetime.now(UTC)


def spec_hash(config_hash: str, data_hash: str, code_rev: str) -> str:
    return stable_hash({"config": config_hash, "data": data_hash, "code": code_rev}, length=24)


def make_run_id(spec: str, now: datetime | None = None) -> str:
    return f"{(now or _now()).strftime('%Y%m%dT%H%M%S')}-{spec[:8]}"


def _json(obj) -> str:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        return str(o)

    def clean(o):  # NaN/inf are not JSON
        if isinstance(o, float) and not np.isfinite(o):
            return None
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    return json.dumps(clean(obj), indent=2, sort_keys=True, default=default)


# ---------------------------------------------------------------------------------------------------- pure parts
def monthly_returns(r: pd.Series) -> pd.DataFrame:
    """Compounded monthly returns: years × months 1..12, plus ``YTD`` (compounded over the year's days)."""
    r = r.dropna()
    if r.empty:
        return pd.DataFrame(columns=[*range(1, 13), "YTD"])
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    table = m.unstack(level=1).reindex(columns=range(1, 13))
    table["YTD"] = (1 + r).groupby(r.index.year).prod() - 1
    table.index.name = "year"
    return table


def contributions(weights: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Approximate contribution per symbol: weight held over the day (previous close) × the asset's return, summed.
    Before costs; it explains direction and concentration, not exact P&L."""
    w = weights.reindex(asset_returns.index).ffill().shift(1)
    c = (w * asset_returns.reindex(columns=w.columns)).sum()
    return (c[c != 0].sort_values(ascending=False).rename("contribution").rename_axis("symbol").reset_index())


def factor_data(scores: pd.DataFrame, open_px: pd.DataFrame, horizons=(1, 5, 10, 21, 63)) -> tuple[pd.DataFrame, dict]:
    """Daily IC and rank autocorrelation, plus decay and quantile spreads. Forward returns follow the execution
    convention of ``research.ic``: a close-t score earns open t+1 → open t+1+h."""
    from quantfund.research.ic import ic_decay, ic_series, ic_summary, quantile_returns, rank_autocorrelation

    fwd1 = open_px.shift(-2) / open_px.shift(-1) - 1  # leaklint: allow QL001 evaluation-only forward returns, never a signal input
    ic = ic_series(scores, fwd1)
    daily = pd.DataFrame({"ic": ic, "rank_autocorr": rank_autocorrelation(scores)})
    daily.index.name = "date"
    q = quantile_returns(scores, fwd1)
    summary = {
        "horizon_days": 1,
        "ic": ic_summary(ic.dropna()) if ic.notna().sum() > 2 else {},
        "decay": {str(k): v for k, v in ic_decay(scores, open_px, horizons).items()},
        "quantile_mean": {str(k): v for k, v in q["mean"].items()},
        "spread_mean": float(q["spread"].mean()),
        "monotonicity": q["monotonicity"],
    }
    return daily, summary


# ---------------------------------------------------------------------------------------------------- writing
def write_bundle(root: str | Path, *, cfg, result, trial, data_hash: str, code_rev: str, dirty: bool = False,
                 bench_close: pd.Series | None = None, scores: pd.DataFrame | None = None,
                 open_px: pd.DataFrame | None = None, asset_close: pd.DataFrame | None = None,
                 cost_grid: dict[float, pd.Series] | None = None, n_trials: float = 1.0, tearsheet_md: str = "",
                 now: datetime | None = None) -> str:
    """Write one bundle atomically and set ``trial.run_id``. Record the trial in the ledger AFTER this returns, so
    a trial never points at a bundle that does not exist."""
    from quantfund.costs.models import break_even_cost
    from quantfund.research.forensics import red_flags
    from quantfund.research.stats import deflated_sharpe, min_track_record_length, probabilistic_sharpe
    from quantfund.research.tearsheet_html import render_all

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    now = now or _now()
    config_hash = cfg.config_hash()
    spec = spec_hash(config_hash, data_hash, code_rev)
    run_id = make_run_id(spec, now)
    trial.run_id = run_id

    r = result.returns.iloc[1:]
    bench_r = bench_close.pct_change().reindex(r.index) if bench_close is not None else None
    returns = pd.DataFrame({"portfolio": r, "gross": result.gross_returns.reindex(r.index),
                            "benchmark": bench_r if bench_r is not None else np.nan,
                            "turnover": result.turnover.reindex(r.index), "costs": result.costs.reindex(r.index),
                            "equity": result.equity.reindex(r.index)})
    returns.index.name = "date"

    net = performance(r, bench_r, result.turnover)
    metrics = {
        "net": net,
        "gross": performance(result.gross_returns.iloc[1:]),
        "benchmark": performance(bench_r.fillna(0)) if bench_r is not None else {},
        "inference": {"psr": probabilistic_sharpe(r), "dsr": deflated_sharpe(r, n_trials), "n_trials": n_trials,
                      "min_trl_years": min_track_record_length(r) / 252, "years": len(r) / 252},
        "break_even_bps": break_even_cost(result.gross_returns.iloc[1:], result.turnover.iloc[1:]) * 1e4,
        "costs_paid": float(result.costs.sum()),
        "cost_grid": {str(k): {"sharpe": (p := performance(v.iloc[1:])).get("sharpe"), "cagr": p.get("cagr")}
                      for k, v in (cost_grid or {}).items()},
        "red_flags": [str(f) for f in red_flags(r, bench_r)],
    }
    manifest = {
        "run_id": run_id, "spec_hash": spec, "created_at": now.isoformat(), "strategy": cfg.strategy,
        "name": cfg.name, "version": cfg.version, "family": trial.family, "trial_id": trial.trial_id,
        "evidence": trial.evidence, "eval_window": list(trial.eval_window or ()), "config": cfg.model_dump(),
        "config_hash": config_hash, "data_hash": data_hash, "data_source": cfg.data.source,
        "survivorship_unsafe": trial.survivorship_unsafe, "code_rev": code_rev, "code_dirty": dirty,
        "prereg_hash": trial.prereg_hash, "exploratory": trial.exploratory, "params": cfg.params,
        "benchmark": cfg.data.benchmark, "n_trials": n_trials,
        "dev_end": str(cfg.research.dev_end) if cfg.research.dev_end else None,
    }

    weights = result.weights.copy()
    weights.index.name = "date"
    last_w = weights.iloc[-1] if len(weights) else pd.Series(dtype=float)
    weights_latest = last_w[last_w != 0].rename("weight").rename_axis("symbol").reset_index()
    if scores is not None and len(scores.dropna(how="all")):
        s = scores.dropna(how="all").iloc[-1].dropna()
        rankings = pd.DataFrame({"symbol": s.index, "score": s.values})
        rankings["rank"] = rankings["score"].rank(ascending=False, method="first").astype(int)
        rankings = rankings.sort_values("rank")
    else:
        rankings = pd.DataFrame(columns=["symbol", "score", "rank"])
    contrib = (contributions(result.weights, asset_close.pct_change()) if asset_close is not None
               else pd.DataFrame(columns=["symbol", "contribution"]))

    tmp = Path(tempfile.mkdtemp(prefix=f".{run_id}.", dir=root))
    tmp.chmod(0o755)  # mkdtemp is 0700; a bundle is ordinary readable evidence
    try:
        returns.to_parquet(tmp / "returns.parquet")
        weights.to_parquet(tmp / "weights.parquet")
        weights_latest.to_csv(tmp / "weights_latest.csv", index=False)
        rankings.to_csv(tmp / "rankings_latest.csv", index=False)
        result.trades.to_parquet(tmp / "trades.parquet")
        contrib.to_csv(tmp / "contributions.csv", index=False)
        if scores is not None and open_px is not None:
            daily, fsum = factor_data(scores, open_px)
            daily.to_parquet(tmp / "factor.parquet")
            (tmp / "factor_summary.json").write_text(_json(fsum))
        (tmp / "metrics.json").write_text(_json(metrics))
        (tmp / "manifest.json").write_text(_json(manifest))
        (tmp / "tearsheet.md").write_text(tearsheet_md)
        _link_plotly(root, tmp)
        render_all(tmp)
        os.replace(tmp, root / run_id)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    with open(root / INDEX, "a") as f:
        f.write(json.dumps({"run_id": run_id, "strategy": cfg.strategy, "family": trial.family,
                            "trial_id": trial.trial_id, "created_at": manifest["created_at"],
                            "evidence": trial.evidence,
                            **{k: (v if isinstance(v, (int, float)) and np.isfinite(v) else None)
                               for k, v in ((k, net.get(k)) for k in HEADLINE)}}, sort_keys=True) + "\n")
    return run_id


def _link_plotly(root: Path, dest: Path) -> None:
    """One copy of plotly.js per runs folder, hard-linked into each bundle (no extra disk, still offline)."""
    import plotly
    from plotly.offline import get_plotlyjs

    static = root / "_static" / f"plotly-{plotly.__version__}.min.js"
    if not static.exists():
        static.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(static, get_plotlyjs())
        static.chmod(0o644)
    try:
        os.link(static, dest / "plotly.min.js")
    except OSError:
        shutil.copyfile(static, dest / "plotly.min.js")


# ---------------------------------------------------------------------------------------------------- reading
def index(root: str | Path) -> list[dict]:
    p = Path(root) / INDEX
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def resolve(root: str | Path, run_id: str) -> Path:
    """A run folder by full id or unique prefix."""
    root = Path(root)
    if (root / run_id).is_dir():
        return root / run_id
    hits = [p for p in root.iterdir() if p.is_dir() and p.name.startswith(run_id) and not p.name.startswith((".", "_"))]
    if len(hits) != 1:
        raise FileNotFoundError(f"run '{run_id}': {'no match' if not hits else f'{len(hits)} matches'} in {root}")
    return hits[0]


def load(path: str | Path) -> dict:
    p = Path(path)
    out = {"path": p, "manifest": json.loads((p / "manifest.json").read_text()),
           "metrics": json.loads((p / "metrics.json").read_text()),
           "returns": pd.read_parquet(p / "returns.parquet"),
           "weights": pd.read_parquet(p / "weights.parquet"),
           "trades": pd.read_parquet(p / "trades.parquet"),
           "contributions": pd.read_csv(p / "contributions.csv")}
    if (p / "factor.parquet").exists():
        out["factor"] = pd.read_parquet(p / "factor.parquet")
        out["factor_summary"] = json.loads((p / "factor_summary.json").read_text())
    return out


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out |= _flatten(v, key + ".")
        else:
            out[key] = v
    return out


def compare(a: str | Path, b: str | Path) -> dict:
    """Differences between two bundles: config keys, data hash, code revision, and headline metrics side by side."""
    ma, mb = (json.loads((Path(p) / "manifest.json").read_text()) for p in (a, b))
    xa, xb = (json.loads((Path(p) / "metrics.json").read_text())["net"] for p in (a, b))
    fa, fb = _flatten(ma["config"]), _flatten(mb["config"])
    config = {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
    ident = {k: (ma.get(k), mb.get(k)) for k in ("data_hash", "code_rev", "code_dirty", "data_source", "evidence",
                                                 "eval_window") if ma.get(k) != mb.get(k)}
    return {"a": ma["run_id"], "b": mb["run_id"], "config": config, "identity": ident,
            "metrics": {k: (xa.get(k), xb.get(k)) for k in HEADLINE}}
