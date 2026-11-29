"""HTML tear sheets built only from a run bundle's files (SPEC-19 §19.2), so any past bundle can be re-rendered.

Three pages: returns, factor and transactions. Each loads ``plotly.min.js`` from its own folder (no network) and
states the evidence kind, eval window and trial count (SPEC-16 principle 3: a backtest is never shown as a track
record).
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "YTD"]
BLUE, GREY, RED, GREEN = "#2a6fdb", "#8a8f98", "#d64545", "#2f9e6e"

CSS = """
:root{--bg:#fff;--fg:#1d2330;--muted:#5f6b7a;--line:#e3e6eb;--card:#f7f8fa}
@media (prefers-color-scheme:dark){:root{--bg:#12151b;--fg:#e6e9ef;--muted:#9aa4b2;--line:#2a2f3a;--card:#1a1e26}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;margin:28px 0 8px}
.meta{color:var(--muted);font-size:13px} .badge{display:inline-block;padding:1px 8px;border-radius:10px;
background:var(--card);border:1px solid var(--line);margin-right:6px}
.warn{color:#b7791f} table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right} th:first-child,td:first-child{text-align:left}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin:10px 0}
nav a{margin-right:14px;color:var(--muted)} pre{white-space:pre-wrap}
"""


def _fmt(v, pct=False, nd=2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}%}" if pct else f"{v:.{nd}f}"


def _page(title: str, manifest: dict, body: str) -> str:
    m = manifest
    window = " → ".join(m.get("eval_window") or []) or "—"
    evidence = m.get("evidence", "?")
    warn = ""
    if evidence == "full_sample":
        warn += '<div class="card warn">Full-sample backtest: this period includes the holdout, so it can never be locked.</div>'
    if m.get("survivorship_unsafe"):
        warn += ('<div class="card warn">Survivorship-unsafe data source: delisted companies are missing, so returns '
                 'are biased upward.</div>')
    nav = " ".join(f'<a href="{f}_tear_sheet.html">{f.title()}</a>' for f in ("returns", "factor", "transactions"))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>{CSS}</style><script src="plotly.min.js"></script></head><body><main>
<nav>{nav}</nav>
<h1>{html.escape(title)}</h1>
<div class="meta"><span class="badge">evidence: {html.escape(str(evidence))}</span>
<span class="badge">window: {html.escape(window)}</span><span class="badge">trials in family (raw K): {_fmt(m.get("n_trials"), nd=0)}</span>
<span class="badge">run {html.escape(m["run_id"])}</span><span class="badge">code {html.escape(str(m.get("code_rev")))}{" (dirty)" if m.get("code_dirty") else ""}</span>
<span class="badge">data {html.escape(str(m.get("data_source")))} · {html.escape(str(m.get("data_hash")))}</span></div>
<p class="meta">A backtest, not a track record. Sharpe is arithmetic annualisation, rf = 0.</p>
{warn}{body}</main></body></html>"""


def _fig(fig, height: int = 360) -> str:
    fig.update_layout(template="plotly_white", margin=dict(l=55, r=20, t=64, b=40), height=height,
                      title=dict(x=0, xanchor="left", y=0.98, yanchor="top", font=dict(size=14)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
                      font=dict(size=12))
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})


def _monthly_table(r: pd.Series) -> pd.DataFrame:
    from quantfund.research.runs import monthly_returns

    return monthly_returns(r)


def returns_page(b: dict) -> str:
    import plotly.graph_objects as go

    ret, mx, man = b["returns"], b["metrics"], b["manifest"]
    r = ret["portfolio"]
    has_b = ret["benchmark"].notna().any()
    body = []

    eq = 100 * (1 + r).cumprod()
    fig = go.Figure(go.Scatter(x=eq.index, y=eq, name="Portfolio", line=dict(color=BLUE)))
    if has_b:
        be = 100 * (1 + ret["benchmark"].fillna(0)).cumprod()
        fig.add_trace(go.Scatter(x=be.index, y=be, name=f"Benchmark ({man.get('benchmark')})", line=dict(color=GREY)))
    if man.get("dev_end"):
        fig.add_vline(x=pd.Timestamp(man["dev_end"]), line_dash="dot", line_color=RED)
    fig.update_layout(title="Equity vs benchmark (indexed to 100)", hovermode="x unified")
    body.append(_fig(fig))

    dd = eq / eq.cummax() - 1
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, name="Portfolio", fill="tozeroy", line=dict(color=RED)))
    if has_b:
        bdd = be / be.cummax() - 1
        fig.add_trace(go.Scatter(x=bdd.index, y=bdd, name="Benchmark", line=dict(color=GREY, dash="dash")))
    fig.update_layout(title="Drawdown comparison", yaxis_tickformat=".0%", hovermode="x unified")
    body.append(_fig(fig))

    mt = _monthly_table(r)
    if len(mt):
        z = (mt.values * 100).round(2)
        lim = np.nanmax(np.abs(z[:, :12])) if np.isfinite(z[:, :12]).any() else 1
        fig = go.Figure(go.Heatmap(z=z, x=MONTHS, y=[str(y) for y in mt.index], colorscale="RdYlGn", zmid=0,
                                   zmin=-lim, zmax=lim, text=[[("" if not np.isfinite(v) else f"{v:.1f}") for v in row]
                                                              for row in z],
                                   texttemplate="%{text}", hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>",
                                   showscale=False))
        fig.update_layout(title="Monthly returns (%)", yaxis_autorange="reversed")
        body.append(_fig(fig, height=max(160, 70 + 32 * len(mt))))

    roll = r.rolling(126).mean() / r.rolling(126).std() * np.sqrt(252)
    fig = go.Figure(go.Scatter(x=roll.index, y=roll, name="Portfolio", line=dict(color=BLUE)))
    if has_b:
        rb = ret["benchmark"].fillna(0)
        fig.add_trace(go.Scatter(x=rb.index, y=rb.rolling(126).mean() / rb.rolling(126).std() * np.sqrt(252),
                                 name="Benchmark", line=dict(color=GREY)))
    fig.add_hline(y=0, line_color=GREY, line_width=1)
    fig.update_layout(title="Rolling 126-day Sharpe", hovermode="x unified")
    body.append(_fig(fig))

    net, bench = mx["net"], mx.get("benchmark") or {}
    rows = [("CAGR", "cagr", True), ("Volatility", "vol", True), ("Sharpe", "sharpe", False),
            ("Sortino", "sortino", False), ("Calmar", "calmar", False), ("Max drawdown", "max_drawdown", True),
            ("Hit rate", "hit_rate", True), ("Tail ratio", "tail_ratio", False), ("CVaR 95% (daily)", "cvar95", True),
            ("Skew", "skew", False)]
    t = "".join(f"<tr><td>{n}</td><td>{_fmt(net.get(k), p)}</td><td>{_fmt(bench.get(k), p)}</td></tr>"
                for n, k, p in rows)
    if "beta" in net:
        t += (f"<tr><td>Beta · alpha (ann.) · IR</td><td colspan=2>{_fmt(net['beta'])} · "
              f"{_fmt(net['alpha_ann'], True)} · {_fmt(net['information_ratio'])}</td></tr>")
    body.append(f"<h2>Performance metrics</h2><table><tr><th></th><th>Portfolio</th><th>Benchmark</th></tr>{t}</table>")

    inf = mx["inference"]
    body.append(f"""<h2>Inference</h2><table>
<tr><td>Probabilistic Sharpe (SR&gt;0)</td><td>{_fmt(inf['psr'], nd=3)}</td></tr>
<tr><td>Deflated Sharpe (raw K = {_fmt(inf['n_trials'], nd=0)})</td><td>{_fmt(inf['dsr'], nd=3)}</td></tr>
<tr><td>Minimum track record</td><td>{_fmt(inf['min_trl_years'], nd=1)} years (have {_fmt(inf['years'], nd=1)})</td></tr></table>""")
    if mx.get("cost_grid"):
        t = "".join(f"<tr><td>{k}×</td><td>{_fmt(v['sharpe'])}</td><td>{_fmt(v['cagr'], True)}</td></tr>"
                    for k, v in sorted(mx["cost_grid"].items(), key=lambda kv: float(kv[0])))
        body.append(f"<h2>Cost sensitivity</h2><table><tr><th>cost multiple</th><th>Sharpe</th><th>CAGR</th></tr>{t}</table>")
    flags = mx.get("red_flags") or []
    body.append("<h2>Forensic red flags</h2>" + ("<ul>" + "".join(f"<li>{html.escape(f)}</li>" for f in flags)
                                                 + "</ul>" if flags else "<p>none</p>"))
    return _page(f"{man['name']}: {man['strategy']} — returns", man, "\n".join(body))


def factor_page(b: dict) -> str:
    import plotly.graph_objects as go

    man = b["manifest"]
    if "factor" not in b:
        return _page(f"{man['name']}: {man['strategy']} — factor", man,
                     "<p>No scores were saved with this run, so there is no factor analysis.</p>")
    f, s = b["factor"], b["factor_summary"]
    body = []
    ic = s.get("ic") or {}
    body.append(f"""<div class="card">Mean daily IC {_fmt(ic.get('mean'), nd=4)} · ICIR {_fmt(ic.get('icir'))} · HAC t {_fmt(ic.get('t_hac'))}
· top-minus-bottom quintile {_fmt(s.get('spread_mean'), True, 3)} per day · monotonicity {_fmt(s.get('monotonicity'))}</div>""")
    fig = go.Figure(go.Bar(x=f.index, y=f["ic"], name="daily IC", marker_color=GREY, opacity=0.5))
    fig.add_trace(go.Scatter(x=f.index, y=f["ic"].rolling(63, min_periods=20).mean(), name="63-day mean",
                             line=dict(color=BLUE)))
    fig.update_layout(title="Information coefficient (score vs next-day open-to-open return)")
    body.append(_fig(fig))
    dec = dict(sorted((s.get("decay") or {}).items(), key=lambda kv: int(kv[0])))  # JSON keys sort as text
    fig = go.Figure(go.Bar(x=[f"{k}d" for k in dec], y=list(dec.values()), marker_color=BLUE))
    fig.update_layout(title="IC by horizon (decay)")
    body.append(_fig(fig))
    qm = dict(sorted((s.get("quantile_mean") or {}).items(), key=lambda kv: int(kv[0])))
    fig = go.Figure(go.Bar(x=[f"Q{k}" for k in qm], y=[v * 1e4 if v is not None else None for v in qm.values()],
                           marker_color=[RED if (v or 0) < 0 else GREEN for v in qm.values()]))
    fig.update_layout(title="Mean next-day return by score quintile (bps)")
    body.append(_fig(fig))
    fig = go.Figure(go.Scatter(x=f.index, y=f["rank_autocorr"], line=dict(color=BLUE)))
    fig.update_layout(title="Rank autocorrelation (1 day): high = slow signal, low turnover")
    body.append(_fig(fig))
    return _page(f"{man['name']}: {man['strategy']} — factor", man, "\n".join(body))


def transactions_page(b: dict) -> str:
    import plotly.graph_objects as go

    man, ret, mx, tr, c = b["manifest"], b["returns"], b["metrics"], b["trades"], b["contributions"]
    net = mx["net"]
    body = [f"""<div class="card">Annual turnover {_fmt(net.get('annual_turnover'), nd=2)}× · costs paid
{mx['costs_paid']:,.0f} · break-even cost {_fmt(mx.get('break_even_bps'), nd=1)} bps one-way · {len(tr):,} trades</div>"""]
    fig = go.Figure(go.Scatter(x=ret.index, y=ret["turnover"].rolling(21, min_periods=1).sum(), line=dict(color=BLUE)))
    fig.update_layout(title="Turnover (rolling 21-day sum)")
    body.append(_fig(fig))
    cc = ret["costs"].cumsum()
    fig = go.Figure(go.Scatter(x=cc.index, y=cc, line=dict(color=RED)))
    fig.update_layout(title="Cumulative costs paid")
    body.append(_fig(fig))
    if len(tr):
        per_m = tr.assign(month=pd.to_datetime(tr["date"]).dt.to_period("M").astype(str)).groupby("month").size()
        fig = go.Figure(go.Bar(x=per_m.index, y=per_m.values, marker_color=GREY))
        fig.update_layout(title="Trades per month")
        body.append(_fig(fig))
    if len(c):
        top = pd.concat([c.head(10), c.tail(10)]).drop_duplicates("symbol").sort_values("contribution")
        fig = go.Figure(go.Bar(x=top["contribution"], y=top["symbol"], orientation="h",
                               marker_color=[RED if v < 0 else GREEN for v in top["contribution"]]))
        fig.update_layout(title="Top contributors and detractors (approx., before costs)", xaxis_tickformat=".1%")
        body.append(_fig(fig, height=max(300, 22 * len(top) + 80)))
    return _page(f"{man['name']}: {man['strategy']} — transactions", man, "\n".join(body))


def render_all(bundle_dir: str | Path) -> list[Path]:
    from quantfund.research.runs import load

    p = Path(bundle_dir)
    b = load(p)
    out = []
    for name, fn in (("returns", returns_page), ("factor", factor_page), ("transactions", transactions_page)):
        path = p / f"{name}_tear_sheet.html"
        path.write_text(fn(b))
        out.append(path)
    return out

