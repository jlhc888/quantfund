"""quantfund dashboard and control panel (SPEC-16 §16.3). Run with ``quantfund dashboard`` (binds 127.0.0.1).

Every view is derived from the sources of truth by ``dashboard.data``; every intervention goes through
``dashboard.controls`` (audited; tighten freely, loosen deliberately, never trade).
"""

from __future__ import annotations

import calendar as _cal
import html
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantfund.dashboard import controls as C
from quantfund.dashboard import data as D

ROOT = Path(os.environ.get("QF_DASHBOARD_ROOT", "."))
CONFIGS_DIR = ROOT / "configs"
DASH_DIR = ROOT / "state" / "dashboard"
RUNS_DIR = ROOT / "runs"
STORE_DIR = ROOT / "data_store"
MARKET_CFG = ROOT / "configs" / "market.yaml"
PAGES: dict = {}
ACCENT, BENCH_C, UP, DOWN, WARN = "#7c3aed", "#94a3b8", "#16a34a", "#dc2626", "#d97706"
SEV_COLOR = {"ACT": DOWN, "WATCH": WARN, "INFO": "#0284c7", "OK": UP}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
.qf-crumb {letter-spacing: .25em; font-weight: 700; font-size: .95rem;}
.qf-crumb span {letter-spacing: normal; font-weight: 400; opacity: .7;}
.qf-chip {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; margin-right:6px;
          border:1px solid rgba(124,58,237,.35); background:rgba(124,58,237,.08);}
.qf-chip.red {border-color:rgba(220,38,38,.5); background:rgba(220,38,38,.10);}
.qf-chip.amber {border-color:rgba(217,119,6,.5); background:rgba(217,119,6,.10);}
.qf-chip.green {border-color:rgba(22,163,74,.5); background:rgba(22,163,74,.10);}
.qf-sub {opacity:.7; font-size:.85rem; margin-top:-.4rem;}
.qf-item {border-left:4px solid; padding:6px 12px; margin:6px 0; border-radius:4px; background:rgba(127,127,127,.06);}
.qf-cal {display:grid; grid-template-columns:repeat(7,1fr); gap:6px;}
.qf-cal div {border-radius:8px; padding:6px 8px; min-height:58px; font-size:.8rem; border:1px solid rgba(127,127,127,.18);}
.qf-cal .hd {min-height:auto; border:none; text-align:center; opacity:.6;}
.qf-cal .v {font-weight:700; font-size:.95rem; margin-top:6px;}
.qf-cal .sel {outline:2px solid #7c3aed;}
.qf-dot {color:#7c3aed; float:right;}
</style>
"""


# ------------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Running the backtest…")
def _strategy(path: str, _mtime: int) -> D.StrategyView:
    return D.load_strategy(path)


def strategy(path: Path) -> D.StrategyView:
    return _strategy(str(path), path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def _ledger(path: str, _key) -> pd.DataFrame:
    return D.ledger_frame(path)


def configs() -> dict[str, Path]:
    return D.discover_configs(CONFIGS_DIR)


def fmt_pct(x, digits=1, sign=True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{digits}%}" if sign else f"{x:.{digits}%}"


def fmt_num(x, digits=2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{digits}f}"


def chip(text: str, tone: str = "") -> str:
    return f'<span class="qf-chip {tone}">{html.escape(text)}</span>'


def header(title: str, sub: str = "") -> None:
    st.markdown('<div class="qf-crumb">QUANTFUND <span>/ Workspace</span></div>', unsafe_allow_html=True)
    st.title(title)
    if sub:
        st.markdown(f'<div class="qf-sub">{html.escape(sub)}</div>', unsafe_allow_html=True)


def fig_layout(fig: go.Figure, h: int = 360, **kw) -> go.Figure:
    opts = dict(height=h, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                legend=dict(orientation="h", y=1.08, x=0)) | kw
    fig.update_layout(**opts)
    return fig


def mark_holdout(fig: go.Figure, view: D.StrategyView, idx: pd.Index) -> None:
    if view.dev_end is not None and len(idx) and idx[0] <= view.dev_end <= idx[-1]:
        fig.add_vline(x=view.dev_end, line_dash="dot", line_color=WARN)
        fig.add_annotation(x=view.dev_end, y=1, yref="paper", text="holdout →", showarrow=False, xanchor="left",
                           font=dict(color=WARN, size=11))


def default_config(cs: dict[str, Path]) -> str:
    """The first config whose account has run (has a journal), else the first config."""
    for n, p in cs.items():
        if (ROOT / D.FundConfig.load(p).state_dir / "journal.jsonl").exists():
            return n
    return next(iter(cs))


def current_cfg():
    cs = configs()
    name = st.session_state.get("strategy") or default_config(cs)
    return name, cs[name], D.FundConfig.load(cs[name])


def operator() -> str:
    return st.session_state.get("operator", "").strip()


# ------------------------------------------------------------------ sidebar
def sidebar() -> None:
    cs = configs()
    with st.sidebar:
        st.markdown("#### Strategy workspace")
        names = list(cs)
        if (pending := st.session_state.pop("_pending_strategy", None)) in names:
            st.session_state["strategy"] = pending  # set before the selectbox exists (Overview row click)
        cur = st.session_state.get("strategy") or default_config(cs)
        st.selectbox("Config", names, index=names.index(cur) if cur in names else 0, key="strategy")
        cfg = D.FundConfig.load(cs[st.session_state["strategy"]])
        a = D.account_summary(cfg)
        lvl = a["kill"]["level_name"]
        chips = chip(f"kill: {lvl}", "green" if lvl == "CLEAR" else "red")
        if a["halt"]:
            chips += chip("HALT", "red")
        appr = a["approval"]
        chips += chip(f"approval: {appr['stage']}" if appr else "no approval", "" if appr else "amber")
        prod = D.production_state(cfg.state_dir)["current"]
        if prod:
            chips += chip(f"production v{prod['version']}",
                          "green" if prod["config_hash"] == cfg.config_hash() else "red")
        st.markdown(chips, unsafe_allow_html=True)
        st.caption(f"{cfg.strategy} {cfg.version} · config {cfg.config_hash()} · state `{cfg.state_dir}`")
        st.divider()
        st.text_input("Operator", key="operator", placeholder="your name (for audited actions)")
        if st.button("Reload data", width="stretch"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()
        st.caption("Local only · reading never writes · controls are audited")


# ------------------------------------------------------------------ strategies
def page_strategies() -> None:
    name, path, cfg = current_cfg()
    v = strategy(path)
    header(f"{cfg.name}", f"Backtest · {cfg.strategy} · {v.returns.index[0].date()} → {v.returns.index[-1].date()}"
           + (f" · development window ends {v.dev_end.date()}, holdout after" if v.dev_end is not None else
              " · no dev/holdout split configured (full-sample, exploratory)"))
    t1, t2, t3, t4, t5 = st.tabs(["Overview", "Calendar", "Holdings & signals", "Tear sheet", "Runs"])
    with t1:
        run_snapshot(cfg)
        overview(v)
    with t2:
        calendar_tab(v)
    with t3:
        holdings_tab(v)
    with t4:
        tearsheet_tab(v)
    with t5:
        runs_tab(cfg)


def overview(v: D.StrategyView) -> None:
    win = st.segmented_control("Window", D.WINDOWS, default="All", key="win") or "All"
    r = D.window(v.returns, win)
    b = D.window(v.bench, win) if v.bench is not None else None
    k = D.kpis(r, b)
    c = st.columns(4)
    c[0].metric("Total return", fmt_pct(k.get("total_return")), help="Compounded net return over the window")
    c[0].caption(f"Benchmark {fmt_pct(k.get('bench_total_return'))}")
    c[1].metric("Annualized return", fmt_pct(k.get("cagr")))
    c[1].caption(f"Benchmark {fmt_pct(k.get('bench_cagr'))} · CAGR")
    c[2].metric("Max drawdown", fmt_pct(k.get("max_drawdown")))
    c[2].caption(f"Benchmark {fmt_pct(k.get('bench_max_drawdown'))} · worst peak-to-trough")
    c[3].metric("Sharpe ratio", fmt_num(k.get("sharpe")))
    c[3].caption(f"Benchmark {fmt_num(k.get('bench_sharpe'))} · annualized")
    st.caption(f"Window {win} · {r.index[0].date()} – {r.index[-1].date()} · in-sample backtest, not a track record")

    with st.container(border=True):
        h1, h2 = st.columns([3, 2])
        h1.subheader("Strategy vs. benchmark")
        mode = h2.segmented_control("Chart", ["Growth", "vs. Benchmark", "Drawdown"], default="Growth",
                                    key="chartmode", label_visibility="collapsed") or "Growth"
        fig = go.Figure()
        if mode == "Growth":
            fig.add_scatter(x=r.index, y=D.growth(r), name="Strategy", line=dict(color=ACCENT, width=2))
            if b is not None:
                fig.add_scatter(x=b.index, y=D.growth(b), name="Benchmark", line=dict(color=BENCH_C))
            fig.update_yaxes(title="Indexed to 100")
        elif mode == "vs. Benchmark" and b is not None:
            rel = D.growth(r) / D.growth(b.reindex(r.index).fillna(0)) * 100
            fig.add_scatter(x=rel.index, y=rel, name="Strategy / benchmark", line=dict(color=ACCENT))
            fig.add_hline(y=100, line_color=BENCH_C, line_dash="dot")
        else:
            fig.add_scatter(x=r.index, y=D.drawdown(r), name="Strategy", fill="tozeroy",
                            line=dict(color=DOWN), fillcolor="rgba(220,38,38,.15)")
            if b is not None:
                fig.add_scatter(x=b.index, y=D.drawdown(b), name="Benchmark", line=dict(color=BENCH_C, dash="dot"))
            fig.update_yaxes(tickformat=".0%")
        mark_holdout(fig, v, r.index)
        st.plotly_chart(fig_layout(fig, 380), width="stretch")

    l, rcol = st.columns(2)
    with l, st.container(border=True):
        st.subheader("Risk vs. return")
        st.caption(f"Annualized return and volatility · {win}")
        fig = go.Figure()
        pts = [("Strategy", k.get("vol"), k.get("cagr"), ACCENT, "circle")]
        if b is not None:
            pts.append(("Benchmark", k.get("bench_vol"), k.get("bench_cagr"), BENCH_C, "square"))
        for nm, x, y, col, sym in pts:
            fig.add_scatter(x=[x], y=[y], name=nm, mode="markers+text", text=[nm], textposition="top center",
                            marker=dict(size=16, color=col, symbol=sym))
        fig.add_hline(y=0, line_color="rgba(127,127,127,.4)")
        fig.update_xaxes(title="Volatility", tickformat=".0%", rangemode="tozero")
        fig.update_yaxes(title="Annualized return", tickformat=".0%")
        st.plotly_chart(fig_layout(fig, 320, hovermode="closest", showlegend=False), width="stretch")
    with rcol, st.container(border=True):
        st.subheader("Trailing returns")
        tr = D.trailing_returns(v.returns, v.bench)
        st.dataframe(tr.style.format({"strategy": "{:+.1%}", "benchmark": "{:+.1%}", "gap_pp": "{:+.1f}"})
                     .map(lambda x: f"color: {UP if x > 0 else DOWN}", subset=["gap_pp"] if "gap_pp" in tr else []),
                     width="stretch")
        st.caption(f"Through {v.returns.index[-1].date()} · gap = strategy − benchmark, percentage points")

    l, rcol = st.columns(2)
    rs = D.risk_score(v.returns, v.bench)
    with l, st.container(border=True):
        st.subheader("Strategy risk score")
        tone = {"Low": UP, "Moderate": "#0284c7", "Elevated": WARN, "High": DOWN}[rs["label"]]
        st.markdown(f"<b style='color:{tone}'>{rs['label']} · {rs['score']:.1f} / 100</b>", unsafe_allow_html=True)
        fig = go.Figure(go.Indicator(mode="gauge+number", value=rs["score"], number=dict(valueformat=".1f"),
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ACCENT),
                                                steps=[dict(range=[0, 25], color="rgba(22,163,74,.35)"),
                                                       dict(range=[25, 50], color="rgba(2,132,199,.25)"),
                                                       dict(range=[50, 75], color="rgba(217,119,6,.35)"),
                                                       dict(range=[75, 100], color="rgba(220,38,38,.35)")])))
        st.plotly_chart(fig_layout(fig, 240), width="stretch")
        st.caption("0 less adverse pressure → 100 more. Mean of today's percentile, within the strategy's own "
                   "history, of: " + ", ".join(f"{n} {x:.0f}" for n, x in rs["components"].items()))
    with rcol, st.container(border=True):
        st.subheader("63-session volatility")
        vol = D.rolling_vol(v.returns)
        bvol = D.rolling_vol(v.bench) if v.bench is not None else None
        m = st.columns(3)
        m[0].metric("Strategy", fmt_pct(vol.iloc[-1], sign=False))
        if bvol is not None:
            m[1].metric("Benchmark", fmt_pct(bvol.iloc[-1], sign=False))
            m[2].metric("Volatility ratio", f"{vol.iloc[-1] / bvol.iloc[-1]:.2f}×")
        fig = go.Figure()
        fig.add_scatter(x=vol.index, y=vol, name="Strategy", line=dict(color=ACCENT))
        if bvol is not None:
            fig.add_scatter(x=bvol.index, y=bvol, name="Benchmark", line=dict(color=BENCH_C, dash="dot"))
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_layout(fig, 250), width="stretch")


def _notes_by_day(strategy_name: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for n in C.Notes(DASH_DIR).all().values():
        if n.get("anchor_date") and n.get("strategy") in (strategy_name, None):
            out.setdefault(n["anchor_date"], []).append(n)
    return out


def calendar_tab(v: D.StrategyView) -> None:
    mt = D.monthly_table(v.returns)
    with st.container(border=True):
        st.subheader("Monthly returns")
        z = mt[list(D.MONTHS)].to_numpy(dtype=float)
        lim = np.nanpercentile(np.abs(z), 95) if np.isfinite(z).any() else 0.01
        fig = go.Figure(go.Heatmap(z=z, x=list(D.MONTHS), y=[str(y) for y in mt.index], zmid=0, zmin=-lim, zmax=lim,
                                   colorscale=[[0, DOWN], [0.5, "rgba(127,127,127,.08)"], [1, UP]], showscale=False,
                                   text=[[("" if not np.isfinite(x) else f"{x:+.1%}") for x in row] for row in z],
                                   texttemplate="%{text}", hovertemplate="%{y} %{x}: %{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", type="category")
        c1, c2 = st.columns([6, 1])
        c1.plotly_chart(fig_layout(fig, 40 + 34 * len(mt), hovermode="closest"), width="stretch")
        c2.dataframe(mt[["Year"]].style.format("{:+.1%}"), height=40 + 34 * len(mt) + 10)
        st.caption("Compounded net daily returns · Year = compounded calendar year")

    months = v.returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    order = st.segmented_control("Order", ["Recent", "Worst first", "Best first"], default="Recent", key="calorder")
    ms = months.sort_values() if order == "Worst first" else months.sort_values(ascending=False) \
        if order == "Best first" else months.sort_index(ascending=False)
    labels = {f"{t:%b %Y} ({x:+.1%})": t for t, x in ms.items()}
    sel = labels[st.selectbox("Month", list(labels), key="calmonth")]
    month_r = v.returns[(v.returns.index.year == sel.year) & (v.returns.index.month == sel.month)]
    bench_m = v.bench.reindex(month_r.index) if v.bench is not None else None
    notes = _notes_by_day(v.cfg.strategy)
    k = st.columns(3)
    k[0].metric("Month return", fmt_pct((1 + month_r).prod() - 1))
    if bench_m is not None:
        k[0].caption(f"Benchmark {fmt_pct((1 + bench_m).prod() - 1)}")
    k[1].metric("Up / down days", f"{(month_r > 0).sum()} / {(month_r < 0).sum()}")
    k[2].metric("Days with notes", sum(1 for d in notes if d.startswith(f"{sel:%Y-%m}")))

    left, right = st.columns([3, 2])
    worst = month_r.idxmin() if len(month_r) else None
    day_opts = [d.date().isoformat() for d in month_r.index]
    with right, st.container(border=True):
        st.markdown("**DAY REVIEW**")
        day = pd.Timestamp(st.selectbox("Day", day_opts, index=day_opts.index(worst.date().isoformat())
                                        if worst is not None else 0, key="calday"))
    with left:
        first, ndays = _cal.monthrange(sel.year, sel.month)
        cells = [f'<div class="hd">{d}</div>' for d in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")]
        cells += ["<div style='border:none'></div>"] * first
        lim = max(month_r.abs().max(), 1e-4) if len(month_r) else 1
        for dnum in range(1, ndays + 1):
            t = pd.Timestamp(year=sel.year, month=sel.month, day=dnum)
            dot = '<span class="qf-dot">●</span>' if t.date().isoformat() in notes else ""
            if t in month_r.index:
                x = month_r[t]
                a = 0.12 + 0.5 * min(abs(x) / lim, 1)
                bg = f"rgba(22,163,74,{a:.2f})" if x >= 0 else f"rgba(220,38,38,{a:.2f})"
                cls = "sel" if t == day else ""
                cells.append(f'<div class="{cls}" style="background:{bg}">{dnum}{dot}<div class="v">{x:+.2%}</div></div>')
            else:
                cells.append(f"<div>{dnum}{dot}<div class='v' style='opacity:.4'>—</div></div>")
        st.markdown(f'<div class="qf-cal">{"".join(cells)}</div>', unsafe_allow_html=True)
        st.caption("Daily net strategy return · green up · red down · ● note · — no session")
    with right:
        dr = v.returns.get(day, np.nan)
        m = st.columns(2)
        m[0].metric("Strategy", fmt_pct(dr, 2))
        if v.bench is not None:
            m[1].metric("Benchmark", fmt_pct(v.bench.get(day, np.nan), 2))
        st.markdown("**What moved the strategy?** · previous-close weights × day return")
        dc = D.day_contributions(v, day)
        if dc.empty:
            st.info("No holdings on the previous close.")
        else:
            st.dataframe(dc.style.format({"return": "{:+.1%}", "weight": "{:+.1%}", "contrib_pp": "{:+.2f}"})
                         .map(lambda x: f"color: {UP if x > 0 else DOWN}", subset=["contrib_pp"]),
                         height=min(36 * len(dc) + 40, 420), width="stretch")
            est = dc["contrib_pp"].sum()
            st.caption(f"Estimated gross {est:+.2f} pp · net {dr * 100:+.2f} pp · difference (costs, trades at the "
                       f"open) {dr * 100 - est:+.2f} pp · largest drag {dc['contrib_pp'].idxmin()} "
                       f"{dc['contrib_pp'].min():+.2f} pp")
        for n in notes.get(day.date().isoformat(), []):
            st.info(f"**{n['title']}** — {n.get('body', '')}")


def holdings_tab(v: D.StrategyView) -> None:
    l, r = st.columns(2)
    with l, st.container(border=True):
        st.subheader("Leadership map")
        hm = D.rank_heatmap(v.scores, top=10).iloc[:, -36:]
        fig = go.Figure(go.Heatmap(z=hm.to_numpy(), x=hm.columns, y=hm.index, zmin=0, zmax=1,
                                   colorscale=[[0, "#111827"], [1, ACCENT]], colorbar=dict(title="rank pct")))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_layout(fig, 360, hovermode="closest"), width="stretch")
        st.caption("Today's top 10 by signal rank · monthly cross-sectional rank percentile · last 3 years")
    with r, st.container(border=True):
        st.subheader("Rank movers")
        mv = D.rank_movers(v.scores, n=10)
        fig = go.Figure(go.Bar(x=mv["move"], y=mv.index, orientation="h",
                               marker_color=[UP if x > 0 else DOWN for x in mv["move"]],
                               customdata=[str(pd.Timestamp(d).date()) for d in mv["date"]],
                               hovertemplate="%{y}: %{x:+.0f} positions on %{customdata}<extra></extra>"))
        st.plotly_chart(fig_layout(fig, 360, hovermode="closest"), width="stretch")
        st.caption(f"Each symbol's largest single-month move in rank position · {len(v.scores.columns)} symbols")
    l, r = st.columns(2)
    with l, st.container(border=True):
        st.subheader("Sector exposure")
        se = D.sector_exposure(v)
        fig = go.Figure()
        fig.add_bar(y=se.index, x=se["long"], name="Long", orientation="h", marker_color=UP)
        fig.add_bar(y=se.index, x=se["short"], name="Short", orientation="h", marker_color=DOWN)
        fig.add_scatter(y=se.index, x=se["net"], name="Net", mode="markers", marker=dict(color=ACCENT, size=11))
        fig.update_layout(barmode="relative")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig_layout(fig, 300, hovermode="closest"), width="stretch")
        st.caption(f"Point-in-time sector known on {v.weights.index[-1].date()} · latest end-of-day weights")
    with r, st.container(border=True):
        st.subheader("Holdings")
        h = D.latest_holdings(v)
        g, n = h["weight"].abs().sum(), h["weight"].sum()
        st.caption(f"{len(h)} names · gross {g:.0%} · net {n:+.1%}")
        st.dataframe(h.style.format({"weight": "{:+.2%}", "rank_pct": "{:.0%}"}), height=300, width="stretch")


def tearsheet_tab(v: D.StrategyView) -> None:
    m = pd.Series(v.metrics, dtype=object).rename("value").to_frame()
    c1, c2 = st.columns([1, 2])
    c1.markdown("**Full-sample metrics**")
    c1.dataframe(m, height=600, width="stretch")
    p = ROOT / "reports" / f"{v.cfg.strategy}_tearsheet.md"
    with c2:
        if p.exists():
            st.caption(f"`{p}` · written by `quantfund backtest` (development window, with cost grid and DSR)")
            st.markdown(p.read_text())
        else:
            st.info(f"No tear sheet yet. Generate one with `quantfund backtest --config {v.path}`.")


# ------------------------------------------------------------------ runs, jobs, production (SPEC-19 §19.6)
def _delta(x, b, pct=True) -> str | None:
    if x is None or b is None or not (np.isfinite(x) and np.isfinite(b)):
        return None
    return f"{(x - b) * 100:+.1f}pp" if pct else f"{x - b:+.2f}"  # vs the benchmark (shown in the help text)


def run_snapshot(cfg) -> None:
    snap = D.run_snapshot(RUNS_DIR, cfg.state_dir, cfg.strategy)
    with st.container(border=True):
        if snap is None:
            st.markdown("**Run snapshot** · no saved runs yet")
            st.caption(f"`quantfund backtest --config <config>` writes one under `{RUNS_DIR}/` (SPEC-19).")
            return
        st.markdown(f"**Run snapshot** · {snap['source']} · run `{snap['run_id']}` · deltas vs benchmark")
        c = st.columns(5)
        c[0].metric("Total return", fmt_pct(snap["total_return"]),
                    _delta(snap["total_return"], snap["bench_total_return"]))
        c[1].metric("Benchmark", fmt_pct(snap["bench_total_return"]), help="Benchmark total return")
        c[2].metric("CAGR", fmt_pct(snap["cagr"]), _delta(snap["cagr"], snap["bench_cagr"]))
        c[3].metric("Max drawdown", fmt_pct(snap["max_drawdown"]),
                    _delta(snap["max_drawdown"], snap["bench_max_drawdown"]))
        c[4].metric("Sharpe", fmt_num(snap["sharpe"]), _delta(snap["sharpe"], snap["bench_sharpe"], pct=False))
        m = snap["manifest"]
        bits = [f"evidence {m.get('evidence')}", "window " + " → ".join(m.get("eval_window") or []),
                f"saved {m.get('created_at', '')[:16].replace('T', ' ')} UTC", f"trial {m.get('trial_id')}"]
        if snap["production"]:
            p = snap["production"]
            match = "matches" if p["config_hash"] == cfg.config_hash() else "does NOT match"
            bits.append(f"production v{p['version']} promoted by {p['by']} · config file {match}")
        if snap["production_missing_bundle"]:
            bits.append("production run's folder is missing; showing the latest run")
        st.caption(" · ".join(bits) + " · recorded at backtest time, not recomputed")


@st.cache_data(show_spinner="Loading the tear sheet…", max_entries=4)
def _inlined_tearsheet(path: str, _mtime: int) -> str:
    """The bundle's HTML with plotly.js inlined (Streamlit's iframe cannot load the bundle's relative script)."""
    p = Path(path)
    js = (p.parent / "plotly.min.js").read_text()
    return p.read_text().replace('<script src="plotly.min.js"></script>', f"<script>{js}</script>")


def runs_tab(cfg) -> None:
    from quantfund.research.runs import compare, resolve

    rf = D.runs_frame(RUNS_DIR, cfg.strategy)
    if rf.empty:
        st.info(f"No run bundles for {cfg.strategy} in `{RUNS_DIR}`. `quantfund backtest` writes one per run.")
        return
    prod = D.production_state(cfg.state_dir)["current"]
    rf = rf.assign(production=rf["run_id"].map(lambda r: f"v{prod['version']}" if prod and r == prod["run_id"] else ""))
    cols = ["run_id", "production", "family", "evidence", "created_at", "cagr", "sharpe", "sortino", "max_drawdown",
            "calmar", "annual_turnover"]
    st.dataframe(rf[[c for c in cols if c in rf]].style.format(
        {"cagr": "{:+.2%}", "max_drawdown": "{:.2%}", "sharpe": "{:.2f}", "sortino": "{:.2f}", "calmar": "{:.2f}",
         "annual_turnover": "{:.1f}×"}, na_rep="—"), width="stretch", hide_index=True,
        height=min(400, 38 + 35 * len(rf)))
    st.caption(f"{len(rf)} bundles in `{RUNS_DIR}` · immutable · newest first")

    ids = list(rf["run_id"])
    with st.container(border=True):
        a, b = st.columns([2, 1])
        rid = a.selectbox("Run", ids, key="run_pick")
        page = b.segmented_control("Tear sheet", ["returns", "factor", "transactions"], default="returns",
                                   key="run_page") or "returns"
        html_path = resolve(RUNS_DIR, rid) / f"{page}_tear_sheet.html"
        if st.toggle("Show tear sheet", key="run_show", help="Loads the bundle's HTML report (about 5 MB)"):
            import streamlit.components.v1 as components

            components.html(_inlined_tearsheet(str(html_path), html_path.stat().st_mtime_ns), height=1500,
                            scrolling=True)
        st.caption(f"File: `{html_path}` (opens offline in any browser)")

    if len(ids) >= 2:
        with st.container(border=True):
            st.subheader("Compare two runs")
            x, y = st.columns(2)
            ra = x.selectbox("A", ids, index=1, key="cmp_a")
            rb = y.selectbox("B", ids, index=0, key="cmp_b")
            d = compare(resolve(RUNS_DIR, ra), resolve(RUNS_DIR, rb))
            met = pd.DataFrame(d["metrics"], index=["A", "B"]).T
            met["B − A"] = met["B"] - met["A"]
            st.dataframe(met.style.format("{:+.3f}", na_rep="—"), width="stretch")
            diffs = [{"what": k, "A": str(v[0]), "B": str(v[1])} for k, v in {**d["identity"], **d["config"]}.items()]
            if diffs:
                st.dataframe(pd.DataFrame(diffs), width="stretch", hide_index=True)
            else:
                st.caption("Same config, data and code.")


def jobs_tab() -> None:
    js = D.jobs_status(ROOT)
    if js["error"]:
        st.warning(js["error"])
        return
    rows = pd.DataFrame([{k: v for k, v in r.items() if k not in ("steps", "run_id", "reason")} for r in js["jobs"]])
    if rows.empty:
        st.caption("No jobs defined in configs/jobs.yaml.")
        return
    stale = [r["job"] for r in js["jobs"] if r["stale"]]
    if stale:
        st.error("Stale (no success by the expected time): " + ", ".join(stale))
    tone = {"success": UP, "partial": WARN, "failed": DOWN, "skipped": BENCH_C}
    st.dataframe(rows.style.map(lambda v: f"color: {tone.get(v, '')}", subset=["status"]), width="stretch",
                 hide_index=True)
    st.caption("Jobs run from launchd via `quantfund job-tick`; enable them in `configs/jobs.yaml`. "
               "This view only reads the run records.")
    ran = [r for r in js["jobs"] if r["run_id"]]
    if ran:
        with st.container(border=True):
            pick = st.selectbox("Last run of", [r["job"] for r in ran], key="job_pick")
            r = next(x for x in ran if x["job"] == pick)
            st.markdown(f"**{pick}** · {r['status']} · run `{r['run_id']}`" + (f" · {r['reason']}" if r["reason"] else ""))
            if r["steps"]:
                st.dataframe(pd.DataFrame([{"step": k, **v} for k, v in r["steps"].items()]), width="stretch",
                             hide_index=True)
                step = st.selectbox("Log", list(r["steps"]), key="job_log")
                st.code(D.job_log(ROOT, r["run_id"], step)[-6000:] or "(empty)", language=None)


def production_tab(cfg) -> None:
    ps = D.production_state(cfg.state_dir)
    if ps["error"]:
        st.error(ps["error"])
    if not ps["versions"]:
        st.info("Nothing promoted for this state folder. Live trading needs a production version; paper and shadow "
                "follow the approval rules until the first promotion.")
    else:
        cur = ps["current"]
        ok = cur["config_hash"] == cfg.config_hash()
        st.markdown(chip(f"current: v{cur['version']}", "green" if ok else "red")
                    + chip("config file matches" if ok else "config file does NOT match: run-daily will halt",
                           "green" if ok else "red"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"version": v["version"], "kind": v["kind"], "run_id": v["run_id"],
                                    "config_hash": v["config_hash"], "trial": v.get("trial_id"),
                                    "stage": (v.get("approval") or {}).get("stage"), "by": v["by"],
                                    "at": v["at"][:19], "reason": v["reason"]} for v in ps["versions"][::-1]]),
                     width="stretch", hide_index=True)
    st.caption("Promotion and rollback are CLI-only (SPEC-16 loosen/CLI-only classes): "
               "`quantfund production-promote`, `quantfund production-rollback`, `quantfund production-show`.")


# ------------------------------------------------------------------ desk, status, overview (SPEC-21)
def _finviz(sym: str) -> str:
    return f"https://finviz.com/quote.ashx?t={sym.replace('^', '')}"


def _snapshot_caption(meta: dict, what: str) -> None:
    if not meta:
        st.caption(f"No {what} yet. Fetch it with `quantfund market-snapshot`.")
        return
    when = meta.get("fetched_at") or meta.get("created_at", "")
    age = (datetime.now(UTC) - datetime.fromisoformat(when)).total_seconds() / 3600 if when else None
    stale = " · [stale]" if age is not None and age > 36 else ""
    errs = len(meta.get("errors") or [])
    st.caption(f"{meta.get('source', '?')} · snapshot {when[:16].replace('T', ' ')} UTC"
               + (f" · {age:.0f} h old" if age is not None else "") + stale
               + (f" · {errs} symbol error(s)" if errs else ""))


def _pct_style(df: pd.DataFrame, cols: list[str]):
    cols = [c for c in cols if c in df]
    return (df.style.format({c: "{:+.2%}" for c in cols} | {"last": "{:,.2f}"}, na_rep="—")
            .map(lambda x: f"color: {UP if x > 0 else DOWN}" if isinstance(x, float) and x == x and x != 0 else "",
                 subset=cols))


def page_desk() -> None:
    from quantfund.data.market import MarketConfig
    from quantfund.features.market_mood import COMPONENTS, fear_greed

    header("Market desk", "Indices, sentiment, sectors, international markets, flows and news · from the latest "
                          "`market-snapshot`")
    mc = MarketConfig.load(MARKET_CFG) if MARKET_CFG.exists() else MarketConfig()
    close = D.market_close(STORE_DIR)
    _, pmeta = D.store_latest(STORE_DIR, "market_prices")
    _snapshot_caption(pmeta, "market prices")
    wl = C.Watchlist(DASH_DIR)

    l, r = st.columns([2, 3])
    with l, st.container(border=True):
        st.subheader("Fear and greed (composite)")
        fg = fear_greed(close, list(mc.scan)) if not close.empty else {"score": float("nan"), "band": "Unavailable",
                                                                         "components": {}, "history": pd.Series(dtype=float),
                                                                         "missing": list(COMPONENTS)}
        if fg["score"] == fg["score"]:
            tone = DOWN if fg["score"] < 45 else (UP if fg["score"] > 55 else BENCH_C)
            st.markdown(f"<b style='color:{tone}'>{fg['band']} · {fg['score']:.0f} / 100</b>", unsafe_allow_html=True)
            fig = go.Figure(go.Indicator(mode="gauge+number", value=fg["score"], number=dict(valueformat=".0f"),
                                         gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ACCENT),
                                                    steps=[dict(range=[0, 25], color="rgba(220,38,38,.35)"),
                                                           dict(range=[25, 45], color="rgba(217,119,6,.30)"),
                                                           dict(range=[45, 55], color="rgba(148,163,184,.30)"),
                                                           dict(range=[55, 75], color="rgba(22,163,74,.25)"),
                                                           dict(range=[75, 100], color="rgba(22,163,74,.45)")])))
            st.plotly_chart(fig_layout(fig, 220), width="stretch")
            comp = pd.DataFrame({"component": list(fg["components"]), "score": list(fg["components"].values())})
            comp["measure"] = comp["component"].map(COMPONENTS)
            st.dataframe(comp.style.format({"score": "{:.0f}"}), hide_index=True, width="stretch")
            st.caption("Our composite of six CNN-style components, each a percentile of its own last year; "
                       "the put/call ratio is omitted (no data). Not CNN's index.")
        else:
            st.info("Needs a market snapshot with S&P 500, VIX, RSP, HYG, IEF and TLT prices.")
    with r, st.container(border=True):
        st.subheader("US markets")
        t = D.perf_table(close, {**mc.indices, **mc.macro})
        if len(t):
            st.dataframe(_pct_style(t.drop(columns=["as_of"]), ["1D", "1W", "1M", "3M", "YTD", "1Y"]),
                         hide_index=True, width="stretch", height=min(460, 38 + 35 * len(t)))
        else:
            st.caption("No prices yet.")

    with st.container(border=True):
        st.subheader("Heatmap")
        hm = D.heatmap_frame(close, {**mc.scan, **{s: "Watchlist" for s in wl.symbols() if s not in mc.scan}})
        if len(hm):
            period = st.segmented_control("Period", ["1D", "1M"], default="1D", key="hm_period") or "1D"
            hm = hm.dropna(subset=[period])
            sec_avg = hm.groupby("sector")[period].mean()
            sec_n = hm.groupby("sector").size()
            ids = [f"s:{x}" for x in sec_avg.index] + [f"t:{x}" for x in hm["symbol"]]
            labels = list(sec_avg.index) + list(hm["symbol"])
            parents = [""] * len(sec_avg) + [f"s:{x}" for x in hm["sector"]]
            vals = list(sec_n.values.astype(float)) + [1.0] * len(hm)
            chg = list(sec_avg.values * 100) + list(hm[period].values * 100)
            lim = max(1.0, float(pd.Series(chg).abs().quantile(0.95)))
            fig = go.Figure(go.Treemap(ids=ids, labels=labels, parents=parents, values=vals, branchvalues="total",
                                       customdata=chg, marker=dict(colors=chg, colorscale="RdYlGn", cmid=0,
                                                                   cmin=-lim, cmax=lim),
                                       texttemplate="%{label}<br>%{customdata:+.1f}%",
                                       hovertemplate="%{label}: %{customdata:+.2f}%<extra></extra>"))
            fig.update_traces(root_color="rgba(0,0,0,0)")
            st.plotly_chart(fig_layout(fig, 460, margin=dict(l=0, r=0, t=10, b=0)), width="stretch")
            sec = D.perf_table(close, mc.sectors)
            if len(sec):
                sec = sec.sort_values(period)
                fig = go.Figure(go.Bar(x=sec[period], y=sec["name"], orientation="h",
                                       marker_color=[UP if v > 0 else DOWN for v in sec[period]]))
                fig.update_xaxes(tickformat=".1%")
                st.plotly_chart(fig_layout(fig, 340, hovermode="closest", showlegend=False), width="stretch")
                st.caption(f"Sector ETFs, {period} return")
        else:
            st.caption("No scan prices yet.")

    with st.container(border=True):
        st.subheader("International markets")
        it = D.perf_table(close, mc.international)
        if len(it):
            st.dataframe(_pct_style(it.drop(columns=["as_of"]), ["1D", "1W", "1M", "3M", "YTD", "1Y"]),
                         hide_index=True, width="stretch", height=min(560, 38 + 35 * len(it)))
            st.caption("Local-currency index levels; each market on its own trading calendar.")
        else:
            st.caption("No international prices yet.")

    a, b = st.columns(2)
    with a, st.container(border=True):
        st.subheader("Unusual volume")
        uv, um = D.store_latest(STORE_DIR, "unusual_volume")
        if len(uv):
            uv = uv.assign(finviz=uv["symbol"].map(_finviz))
            st.dataframe(uv[["symbol", "sector", "ratio", "return", "volume", "finviz"]].style.format(
                {"ratio": "{:.1f}×", "return": "{:+.2%}", "volume": "{:,.0f}"}), hide_index=True, width="stretch",
                column_config={"finviz": st.column_config.LinkColumn("Finviz", display_text="open")})
        else:
            st.caption("None flagged in the last snapshot." if um else "No snapshot yet.")
        st.caption("Last volume ≥ 2.5× its 20-day average")
    with b, st.container(border=True):
        st.subheader("New unusual options positions")
        uo, om = D.store_latest(STORE_DIR, "unusual_options")
        if len(uo):
            st.dataframe(uo.head(25)[["symbol", "type", "strike", "expiry", "volume", "open_interest", "vol_oi",
                                      "notional", "iv"]].style.format(
                {"strike": "{:,.1f}", "volume": "{:,.0f}", "open_interest": "{:,.0f}", "vol_oi": "{:.1f}×",
                 "notional": "${:,.0f}", "iv": "{:.0%}"}, na_rep="—"), hide_index=True, width="stretch")
        else:
            st.caption("None flagged in the last snapshot." if om else "No snapshot yet.")
        st.caption("Volume ≥ 500 and ≥ 2× open interest (positions opened today), nearest two expiries, by notional")

    with st.container(border=True):
        st.subheader("Breaking news")
        news, nm = D.store_latest(STORE_DIR, "market_news")
        _snapshot_caption(nm, "news")
        for _, n in news.head(20).iterrows():
            when = pd.Timestamp(n["time"]).strftime("%b %d %H:%M") if pd.notna(n["time"]) else ""
            st.markdown(f"- [{html.escape(str(n['title']))}]({n['link']}) · {html.escape(str(n['publisher']))} · "
                        f"{when} UTC · via `{n['tickers']}` feed")

    with st.container(border=True):
        st.subheader("Smart money")
        sm = D.smart_money(STORE_DIR)
        tabs = st.tabs(["Insider buys", "Congress", "13D/G", "13F"])
        for tab, key, how in zip(tabs, ("insider_buys", "congress", "13d_13g", "13f"),
                                 ("quantfund provider-fetch --dataset insiders or edgar-fetch --kind form4",
                                  "quantfund congress-fetch --year <year>",
                                  "quantfund provider-fetch --provider equibles --dataset beneficial_ownership",
                                  "quantfund edgar-fetch --kind 13f")):
            with tab:
                df = sm.get(key)
                if df is not None and len(df):
                    st.dataframe(df, hide_index=True, width="stretch")
                else:
                    st.caption(f"No data yet: `{how}`")

    fz, fm = D.store_latest(STORE_DIR, "finviz_screen")
    if fm:
        with st.container(border=True):
            st.subheader("Finviz screens")
            for name in fz["screen"].unique() if len(fz) else []:
                st.markdown(f"**{name}**")
                st.dataframe(fz[fz["screen"] == name].drop(columns=["screen"]), hide_index=True, width="stretch")

    with st.container(border=True):
        st.subheader("Watchlist")
        syms = wl.symbols()
        if syms:
            t = D.perf_table(close, {s: wl.entries()[s]["by"] for s in syms})
            flags_v = set(D.store_latest(STORE_DIR, "unusual_volume")[0].get("symbol", pd.Series(dtype=str)))
            flags_o = set(D.store_latest(STORE_DIR, "unusual_options")[0].get("symbol", pd.Series(dtype=str)))
            base = pd.DataFrame({"symbol": syms})
            t = base.merge(t, on="symbol", how="left") if len(t) else base
            t["unusual"] = t["symbol"].map(lambda x: " ".join(f for f, s_ in (("volume", flags_v), ("options", flags_o))
                                                               if x in s_))
            t["finviz"] = t["symbol"].map(_finviz)
            cols = [c for c in ("symbol", "last", "1D", "1M", "YTD", "unusual", "finviz") if c in t]
            st.dataframe(_pct_style(t[cols], ["1D", "1M", "YTD"]), hide_index=True, width="stretch",
                         column_config={"finviz": st.column_config.LinkColumn("Finviz", display_text="open")})
            st.caption("New symbols get prices at the next `market-snapshot`.")
        else:
            st.caption("Empty. Add a ticker below.")
        c1, c2, c3 = st.columns([2, 1, 1])
        sym = c1.text_input("Ticker", key="wl_sym", placeholder="NVDA", label_visibility="collapsed")
        if c2.button("Add", width="stretch", key="wl_add"):
            if _need_operator():
                try:
                    wl.add(sym, operator())
                    st.rerun()
                except C.ControlRefused as e:
                    st.error(str(e))
        if c3.button("Remove", width="stretch", key="wl_rm"):
            if _need_operator():
                try:
                    wl.remove(sym, operator())
                    st.rerun()
                except C.ControlRefused as e:
                    st.error(str(e))


def page_status() -> None:
    from quantfund.ops.status import broker_rows, provider_rows, read_checks

    header("System status", "Data providers, news and brokers · passive view from files, plus the last "
                            "`status-check`")
    tone = {"ok": UP, "stale": WARN, "never fetched": BENCH_C, "not configured": BENCH_C, "failing": DOWN,
            "never checked": BENCH_C, "built-in": BENCH_C}
    prov = pd.DataFrame(provider_rows(STORE_DIR, ROOT))
    prov = prov.astype(object).where(prov.notna(), "—")
    with st.container(border=True):
        st.subheader("Data providers and news")
        bad = prov[prov["state"].isin(["stale"])]
        if len(bad):
            st.warning("Stale: " + ", ".join(bad["provider"]))
        show = prov[["provider", "state", "configured", "needs", "last_success", "age_hours", "datasets", "purpose"]]
        st.dataframe(show.style.map(lambda v: f"color: {tone.get(v, '')}", subset=["state"]), hide_index=True,
                     width="stretch")
        st.caption("Configured = the variable is set (values are never shown) · last success = newest store version "
                   "written from that source")
    with st.container(border=True):
        st.subheader("Last active check")
        chk = read_checks(ROOT / "state" / "system_status.json")
        if chk.get("results"):
            st.caption(f"`quantfund status-check` at {str(chk['checked_at'])[:16].replace('T', ' ')} UTC")
            st.dataframe(pd.DataFrame(chk["results"]).style.map(
                lambda v: f"color: {UP if v else DOWN}" if isinstance(v, bool) else "", subset=["ok"]),
                hide_index=True, width="stretch")
        else:
            st.caption("No active check yet: `quantfund status-check` (also a scheduled job).")
    with st.container(border=True):
        st.subheader("Brokers")
        br = pd.DataFrame(broker_rows(configs()))
        br = br.astype(object).where(br.notna(), "—")
        st.dataframe(br.style.map(lambda v: f"color: {tone.get(v, '')}", subset=["state"]), hide_index=True,
                     width="stretch")
        st.caption("Real brokers come from `execution.venue` in a config (SPEC-20); checks are written by "
                   "`venue-check` and `status-check`.")
    l, r = st.columns(2)
    with l, st.container(border=True):
        st.subheader("Scheduled jobs")
        js = D.jobs_status(ROOT)
        if js["error"]:
            st.caption(js["error"])
        else:
            st.dataframe(pd.DataFrame([{k: v for k, v in x.items() if k in ("job", "enabled", "status", "last_run",
                                                                            "stale")} for x in js["jobs"]]),
                         hide_index=True, width="stretch")
    with r, st.container(border=True):
        st.subheader("Safety latches")
        rows = []
        for sd, (name, cfg) in D.unique_accounts(configs()).items():
            a = D.account_summary(cfg)
            rows.append({"account": sd, "kill switch": a["kill"]["level_name"], "HALT": bool(a["halt"]),
                         "approval": (a["approval"] or {}).get("stage", "none"), "errors": len(a["errors"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def page_overview() -> None:
    header("Strategies overview", "Every strategy: live, paper and backtest · select a row for its details")
    ov = D.strategy_overview(configs(), RUNS_DIR)
    if ov.empty:
        st.info("No strategy configs found.")
        return
    counts = ov["stage"].value_counts()
    c = st.columns(3)
    for col, stage in zip(c, ("live", "paper", "backtest")):
        col.metric(stage.title(), int(counts.get(stage, 0)))
    fmt = {"nav": "{:,.0f}", "return": "{:+.2%}", "sharpe": "{:.2f}", "max_dd": "{:.2%}",
           "backtest_sharpe": "{:.2f}", "backtest_cagr": "{:+.2%}", "backtest_max_dd": "{:.2%}"}
    shown = ov.copy()
    for c, f in fmt.items():  # formatted as text so empty cells read "—" (Streamlit ignores na_rep on Styler)
        shown[c] = [f.format(v) if pd.notna(v) else "—" for v in ov[c]]
    sel = st.dataframe(shown, hide_index=True, width="stretch",
                       on_select="rerun", selection_mode="single-row",
                       key=f"ov_sel_{st.session_state.get('_ov_nonce', 0)}")
    st.caption("nav, return, sharpe and max_dd come from the account's journal (live or paper); the backtest_ columns "
               "come from the strategy's latest run bundle. A backtest is not a track record.")
    rows = (sel.selection.rows if sel is not None and hasattr(sel, "selection") else [])
    if rows:
        st.session_state["_pending_strategy"] = ov.iloc[rows[0]]["config"]  # applied by the sidebar next run
        st.session_state["_ov_nonce"] = st.session_state.get("_ov_nonce", 0) + 1  # coming back starts unselected
        if "strategies" in PAGES:
            st.switch_page(PAGES["strategies"])


# ------------------------------------------------------------------ accounts
def page_accounts() -> None:
    header("Accounts", "Each broker account and all of them together · from each account's journal · read-only")
    close = D.market_close(STORE_DIR)
    ao = D.account_overview(configs(), close["SPY"] if "SPY" in close else None)
    with st.container(border=True):
        st.subheader("By broker")
        rows = ao["rows"]
        if len(rows):
            cm = ao["combined_metrics"]
            cols = ["account", "broker", "mode", "nav", "gain", "return", "sharpe", "max_dd", "current_dd", "sessions"]
            tbl = rows[[c for c in cols if c in rows]]
            if cm:
                tbl = pd.concat([tbl, pd.DataFrame([{"account": "all accounts", "broker": "", "mode": "", **cm}])[
                    [c for c in cols if c in tbl]]], ignore_index=True)
            st.dataframe(tbl.style.format({"nav": "{:,.0f}", "gain": "{:+,.0f}", "return": "{:+.2%}",
                                           "sharpe": "{:.2f}", "max_dd": "{:.2%}", "current_dd": "{:.2%}"},
                                          na_rep="—"), hide_index=True, width="stretch")
        eqs = {k: v for k, v in ao["equity"].items() if len(v)}
        if eqs:
            t1, t2, t3 = st.tabs(["Equity", "Drawdown", "Portfolio beta (63 sessions)"])
            with t1:
                fig = go.Figure()
                for k, e in eqs.items():
                    fig.add_scatter(x=e.index, y=e, name=k, mode="lines")
                if len(ao["combined"]) and len(eqs) > 1:
                    fig.add_scatter(x=ao["combined"].index, y=ao["combined"], name="all accounts",
                                    line=dict(color=ACCENT, width=3))
                st.plotly_chart(fig_layout(fig, 320), width="stretch")
            with t2:
                fig = go.Figure()
                for k, e in eqs.items():
                    fig.add_scatter(x=e.index, y=e / e.cummax() - 1, name=k, mode="lines")
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(fig_layout(fig, 300), width="stretch")
            with t3:
                if ao["beta"]:
                    fig = go.Figure()
                    for k, b in ao["beta"].items():
                        fig.add_scatter(x=b.index, y=b, name=k, mode="lines")
                    fig.add_hline(y=0, line_color=BENCH_C, line_dash="dot")
                    st.plotly_chart(fig_layout(fig, 300), width="stretch")
                    st.caption("Rolling 63-session beta of daily NAV returns to SPY")
                else:
                    st.caption("Needs SPY in the market snapshot and at least 20 sessions of account history.")
        else:
            st.caption("No completed runs yet in any account.")
    accts = D.unique_accounts(configs())
    rows, summaries = [], {}
    for sd, (name, cfg) in accts.items():
        a = D.account_summary(cfg)
        summaries[sd] = (name, cfg, a)
        rows.append({"account": sd, "config": name, "mode": (a["approval"] or {}).get("stage", "paper (unapproved)"),
                     "NAV": a["nav"], "net P&L": a.get("pnl"), "net return": a.get("ret"), "Sharpe": a.get("sharpe"),
                     "max DD": a.get("max_dd"), "sessions": len(a["equity"]), "working orders": a["working_orders"],
                     "kill switch": a["kill"]["level_name"], "HALT": bool(a["halt"]), "errors": len(a["errors"])})
    df = pd.DataFrame(rows).set_index("account")
    st.dataframe(df.style.format({"NAV": "{:,.0f}", "net P&L": "{:+,.0f}", "net return": "{:+.2%}",
                                  "Sharpe": "{:.2f}", "max DD": "{:.2%}"}, na_rep="—"), width="stretch")
    st.caption("NAV from run_completed events · each account uses its own dates · deposits not modelled")
    sd = st.selectbox("Account", list(summaries), key="acct")
    name, cfg, a = summaries[sd]
    st.subheader(sd)
    chips = chip(f"kill: {a['kill']['level_name']}", "green" if a["kill"]["level"] == 0 else "red")
    chips += chip("HALT present", "red") if a["halt"] else ""
    appr = a["approval"]
    chips += chip(f"{appr['stage']} approval to {appr['expires_at'][:10]}" if appr else "no approval", "" if appr else "amber")
    st.markdown(chips, unsafe_allow_html=True)
    for e in a["errors"]:
        st.error(e)
    if not a["exists"]:
        st.info(f"`{sd}` does not exist yet: no run has happened. Start one with "
                f"`quantfund run-daily --config configs/{name}.yaml`.")
        return
    l, r = st.columns([3, 2])
    with l, st.container(border=True):
        st.markdown("**NAV**")
        if len(a["equity"]):
            fig = go.Figure(go.Scatter(x=a["equity"].index, y=a["equity"], line=dict(color=ACCENT), mode="lines+markers"))
            st.plotly_chart(fig_layout(fig, 280), width="stretch")
        else:
            st.info("No completed run yet.")
    with r, st.container(border=True):
        st.markdown("**Positions** (book snapshot at the last completed run)")
        pos = pd.Series(a["positions"], dtype=float)
        pos = pos[pos != 0]
        st.dataframe(pos.rename("shares").to_frame() if len(pos) else pd.DataFrame({"shares": []}), height=280,
                     width="stretch")
        st.caption(f"{a['working_orders']} order(s) working at the venue")
    with st.container(border=True):
        st.markdown("**Recent decisions**")
        dec = pd.DataFrame([{k: d.get(k) for k in ("as_of", "status", "nav", "n_orders", "n_accepted", "config_hash")}
                            for d in a["decisions"][::-1]])
        st.dataframe(dec, width="stretch") if len(dec) else st.caption("none")


# ------------------------------------------------------------------ research
def page_research() -> None:
    _, _, cfg = current_cfg()
    lp = ROOT / cfg.ledger_path
    header("Research", "Sweep evidence from the hash-chained ledger · in-sample results, deflate before believing")
    df = _ledger(str(lp), D.file_mtimes(lp))
    if df.empty:
        st.info(f"The ledger at `{lp}` has no trials. Record one with `quantfund backtest --config <config>`.")
        return
    lc = D.lifecycle_states(ROOT / cfg.research.lifecycle_dir)
    fs = D.family_summary(df, lc)
    q = st.text_input("Search sweeps", placeholder="family or strategy…", key="rsearch")
    view = fs[fs.index.str.contains(q, case=False) | fs["strategies"].str.contains(q, case=False)] if q else fs
    st.dataframe(view[["strategies", "trials", "best_sharpe", "median_sharpe", "first_sharpe", "latest_sharpe",
                       "lifecycle", "holdout_sharpe", "window_start", "window_end", "updated"]]
                 .style.format({c: "{:.2f}" for c in ("best_sharpe", "median_sharpe", "first_sharpe", "latest_sharpe",
                                                      "holdout_sharpe")}, na_rep="—"), width="stretch")
    st.caption("Development-window metrics; the holdout column is the one-shot test after the lock")
    fam = st.selectbox("Sweep", list(view.index), key="rfam")
    if fam is None:
        return
    sub = df[df["family"] == fam].sort_values("created_at").reset_index(drop=True)
    dev = sub[sub["evidence"] != "holdout"]
    st.subheader(fam)
    info = lc.get(fam, {"state": "DEVELOPMENT"})
    tone = {"HOLDOUT_PASSED": "green", "HOLDOUT_FAILED": "red", "LOCKED": "amber"}.get(info["state"], "")
    st.markdown(chip(f"lifecycle: {info['state']}", tone) + chip(f"{len(dev)} dev trials")
                + chip(f"{int(dev['exploratory'].sum())} exploratory"), unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["Summary", "How the search evolved", "Parameter responses", "Trials & equity"])
    with t1:
        c = st.columns(4)
        c[0].metric("Best Sharpe (dev)", fmt_num(dev["sharpe"].max()))
        c[1].metric("Median Sharpe (dev)", fmt_num(dev["sharpe"].median()))
        c[2].metric("Trials", len(dev))
        hold = sub[sub["evidence"] == "holdout"]
        c[3].metric("Holdout Sharpe", fmt_num(hold["sharpe"].iloc[-1]) if len(hold) else "—")
        if "lock" in info:
            lk = info["lock"]
            st.markdown(f"**Lock** `{lk.get('lock_id')}` · selected trial `{lk.get('selected_trial')}` by "
                        f"`{lk.get('metric')}` · holdout window {lk.get('holdout_window')}")
        if "holdout" in info:
            st.write(info["holdout"])
        if len(dev) >= 2 and st.button("Compute cohort statistics (effective K, DSR, PBO, Reality Check)"):
            from quantfund.research.ledger import Ledger

            with st.spinner("Bootstrapping…"):
                rep = Ledger(lp).cohort_report(fam)
            st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()})
    with t2:
        fig = go.Figure()
        fig.add_scatter(x=dev.index + 1, y=dev["sharpe"], mode="markers", name="trial",
                        marker=dict(color=ACCENT, size=10), text=dev["trial_id"])
        fig.add_scatter(x=dev.index + 1, y=dev["sharpe"].cummax(), mode="lines", name="best so far",
                        line=dict(color=BENCH_C, shape="hv"))
        fig.update_xaxes(title="trial #")
        fig.update_yaxes(title="Sharpe (dev)")
        st.plotly_chart(fig_layout(fig, 340, hovermode="closest"), width="stretch")
        st.caption("A rising 'best so far' with many trials is what deflation exists for: the expected maximum of K "
                   "zero-skill Sharpes grows like √(2 ln K)")
    with t3:
        params = [c for c in dev.columns if c.startswith("p.") and dev[c].notna().any()]
        numeric = [p for p in params if pd.to_numeric(dev[p], errors="coerce").nunique() >= 2]
        if not numeric:
            st.info("No numeric parameter varies across this family's trials yet.")
        cols = st.columns(2)
        for i, p in enumerate(numeric):
            pr = D.parameter_response(dev, p)
            with cols[i % 2], st.container(border=True):
                st.markdown(f"**{p[2:]}** · Spearman ρ {pr['spearman']:+.3f}")
                fig = go.Figure()
                fig.add_scatter(x=pr["points"][p], y=pr["points"]["sharpe"], mode="markers", name="trials",
                                marker=dict(color=ACCENT, opacity=.6))
                if len(pr["binned"]):
                    fig.add_scatter(x=pr["binned"]["x"], y=pr["binned"]["median"], mode="lines+markers",
                                    name="binned median", line=dict(color=ACCENT, width=3))
                if np.isfinite(pr["best"]):
                    fig.add_vline(x=pr["best"], line_dash="dot", line_color=WARN,
                                  annotation_text=f"best bin {pr['best']:g}")
                st.plotly_chart(fig_layout(fig, 280, hovermode="closest"), width="stretch")
    with t4:
        st.dataframe(sub.drop(columns=["family"]).style.format(
            {"sharpe": "{:.2f}", "cagr": "{:+.2%}", "max_drawdown": "{:.2%}", "annual_turnover": "{:.2f}"},
            na_rep="—"), width="stretch")
        pick = st.multiselect("Equity curves", list(sub["trial_id"]), default=list(sub["trial_id"])[:4], key="rtrials")
        fig = go.Figure()
        for tid in pick:
            rr = D.ledger_returns(lp, tid)
            if rr is not None:
                ev = sub.loc[sub["trial_id"] == tid, "evidence"].iloc[0]
                fig.add_scatter(x=rr.index, y=D.growth(rr), name=f"{tid} ({ev})")
        st.plotly_chart(fig_layout(fig, 340), width="stretch")


# ------------------------------------------------------------------ operations
@st.cache_data(ttl=60, show_spinner="Building the brief…")
def _brief(path: str, with_data: bool, _key):
    from quantfund.live.brief import build_brief
    from quantfund.pipeline import load_panel

    cfg = D.FundConfig.load(path)
    return build_brief(cfg, panel=load_panel(cfg) if with_data else None, config_path=path,
                       qualification_path=str(ROOT / "reports" / "qualification.json"))


def page_operations() -> None:
    name, path, cfg = current_cfg()
    header("Operations", f"{cfg.strategy} {cfg.version} · state `{cfg.state_dir}`")
    t1, t2, t3, t4, t5, t6 = st.tabs(["Attention center", "Control panel", "Audit trail", "Brief preferences",
                                      "Jobs", "Production"])
    with t1:
        attention(path, cfg)
    with t2:
        control_panel(path, cfg)
    with t3:
        a = D.account_summary(cfg)
        if not a["audit"]:
            st.caption("No control actions recorded for this account.")
        else:
            st.dataframe(pd.DataFrame([{"seq": e["seq"], "ts": e["ts"][:19], "event": e["event"],
                                        **{k: v for k, v in e["payload"].items() if k != "result"}}
                                       for e in a["audit"][::-1]]), width="stretch")
            st.caption(f"`{cfg.state_dir}/control_audit.jsonl` · hash-chained, validated on every read")
    with t4:
        preferences_tab()
    with t5:
        jobs_tab()
    with t6:
        production_tab(cfg)


def attention(path: Path, cfg) -> None:
    from quantfund.live.brief import Severity

    c1, c2 = st.columns([3, 1])
    view = c1.segmented_control("View", ["daily", "weekly"], default="daily", key="bview") or "daily"
    with_data = c2.toggle("Market-data checks", value=True, key="bdata")
    try:
        b = _brief(str(path), with_data, D.file_mtimes(cfg.state_dir, ROOT / cfg.research.lifecycle_dir))
    except Exception as e:  # noqa: BLE001
        st.error(f"Brief failed to build: {e}")
        return
    prefs = C.Preferences.load(DASH_DIR)
    items = C.filter_items(b.items, prefs, view)
    hidden = len(b.items) - len(items)
    k = b.kpis
    m = st.columns(5)
    m[0].metric("Session", str(b.as_of.date()))
    m[1].metric("NAV", f"{k['nav']:,.0f}" if "nav" in k else "—", fmt_pct(k.get("day_ret"), 2) if "nav" in k else None)
    m[2].metric("Drawdown", fmt_pct(k.get("drawdown"), 2) if "drawdown" in k else "—")
    m[3].metric("Working orders", k.get("working_orders", 0))
    m[4].metric("Worst", b.worst.name)
    st.markdown(" ".join(chip(f"{n} {s}", {"ACT": "red", "WATCH": "amber", "OK": "green"}.get(s, ""))
                         for s, n in b.counts.items() if n), unsafe_allow_html=True)
    if hidden:
        st.caption(f"{hidden} INFO/OK item(s) hidden by brief preferences · ACT and WATCH are never hidden")
    for title, sevs in (("Action queue", (Severity.ACT, Severity.WATCH)), ("Context", (Severity.INFO,)),
                        ("Checked and fine", (Severity.OK,))):
        sel = [i for i in items if i.severity in sevs]
        st.markdown(f"#### {title}")
        if not sel:
            st.caption("nothing needs attention" if sevs[0] != Severity.OK else "—")
        for i in sel:
            col = SEV_COLOR[i.severity.name]
            body = f"<b style='color:{col}'>{i.severity.name}</b> · <span style='opacity:.6'>{html.escape(i.area)}" \
                   f"</span> · {html.escape(i.title)}"
            if i.detail:
                body += f"<br><span style='opacity:.75;font-size:.85rem'>{html.escape(i.detail)}</span>"
            st.markdown(f'<div class="qf-item" style="border-color:{col}">{body}</div>', unsafe_allow_html=True)
            if i.command:
                st.code(i.command, language="bash")
    st.caption(f"Generated {b.generated_at:%Y-%m-%d %H:%M} UTC · read-only · same checks as `quantfund brief`")


def _need_operator() -> bool:
    if not operator():
        st.warning("Enter your name in the sidebar **Operator** field to enable controls.")
        return False
    return True


def control_panel(path: Path, cfg) -> None:
    from quantfund.risk.killswitch import KillLevel

    a = D.account_summary(cfg)
    s = st.columns(3)
    s[0].metric("Kill switch", a["kill"]["level_name"])
    if a["kill"].get("reason"):
        s[0].caption(f"{a['kill']['reason']} · since {str(a['kill'].get('since'))[:19]}")
    s[1].metric("HALT sentinel", "present" if a["halt"] else "absent")
    appr = a["approval"]
    s[2].metric("Approval", appr["stage"] if appr else "none")
    if appr:
        s[2].caption(f"by {appr['approved_by']} · expires {appr['expires_at'][:10]} · config {appr['config_hash']}")
    ok = _need_operator()

    def act(fn, *args, **kw):
        try:
            res = fn(cfg, *args, **kw)
            st.success(f"Done: {res}")
            st.cache_data.clear()
        except C.ControlRefused as e:
            st.error(f"Refused: {e}")

    st.markdown("### Tighten")
    st.caption("Safer immediately; needs your name and a reason. Every attempt is written to the audit trail.")
    c1, c2, c3 = st.columns(3)
    with c1.form("trip"):
        st.markdown("**Trip kill switch**")
        lvl = st.selectbox("Level", [k.name for k in KillLevel if k != KillLevel.CLEAR])
        reason = st.text_input("Reason", key="trip_reason")
        if st.form_submit_button("Trip", type="primary", disabled=not ok):
            act(C.trip_kill, lvl, operator(), reason)
    with c2.form("halt"):
        st.markdown("**Write HALT sentinel**")
        st.caption("No run will start while it exists")
        reason = st.text_input("Reason", key="halt_reason")
        if st.form_submit_button("Write HALT", type="primary", disabled=not ok):
            act(C.set_halt, operator(), reason)
    with c3.form("revoke"):
        st.markdown("**Revoke approval**")
        st.caption("Stops approval-gated runs")
        reason = st.text_input("Reason", key="revoke_reason")
        if st.form_submit_button("Revoke", type="primary", disabled=not ok or not appr):
            act(C.revoke_approval, operator(), reason)

    st.markdown("### Loosen")
    st.caption(f"Re-enables trading; also type the strategy name **{cfg.strategy}** to confirm.")
    c1, c2 = st.columns(2)
    with c1.form("reset"):
        st.markdown("**Reset kill switch**")
        reason = st.text_input("Reason (what was fixed)", key="reset_reason")
        confirm = st.text_input("Confirm strategy name", key="reset_confirm")
        if st.form_submit_button("Reset", disabled=not ok or a["kill"]["level"] == 0):
            act(C.reset_kill, operator(), reason, confirm)
    with c2.form("unhalt"):
        st.markdown("**Remove HALT sentinel**")
        reason = st.text_input("Reason (what was fixed)", key="unhalt_reason")
        confirm = st.text_input("Confirm strategy name", key="unhalt_confirm")
        if st.form_submit_button("Remove HALT", disabled=not ok or not a["halt"]):
            act(C.clear_halt, operator(), reason, confirm)

    st.markdown("### Preview")
    if st.button("Dry-run today's decision (no lock, no journal, no broker save)"):
        with st.spinner("Running the daily pipeline in dry-run mode…"):
            try:
                out = C.dry_run_preview(cfg)
            except Exception as e:  # noqa: BLE001
                out = {"status": "error", "detail": str(e)}
        st.markdown(f"**{out['status']}** · {out.get('as_of', '')}")
        det = out.get("detail") or {}
        if isinstance(det, dict) and det.get("orders"):
            st.dataframe(pd.DataFrame(det["orders"]), width="stretch")
            if det.get("rejected"):
                st.warning(f"Pre-trade rejected: {det['rejected']}")
        else:
            st.write(det)

    st.markdown("### CLI only")
    st.caption("Granting approvals and real runs need the writer lock or a qualification hash; they never sit behind a "
               "button.")
    st.code("\n".join(f"{cmd.replace('<config>', str(path))}" for cmd in C.CLI_ONLY.values()), language="bash")


def preferences_tab() -> None:
    prefs = C.Preferences.load(DASH_DIR)
    st.markdown("Choose how often each brief topic appears. **ACT and WATCH items always show**: preferences only "
                "filter INFO and OK.")
    if prefs.updated_by:
        st.caption(f"Last saved by {prefs.updated_by} at {prefs.updated_at[:19]} UTC")
    with st.form("prefs"):
        cols = st.columns(3)
        new = {}
        for i, area in enumerate(C.AREAS):
            new[area] = cols[i % 3].segmented_control(area, C.CADENCES, default=prefs.topics.get(area, "daily"),
                                                      key=f"pref_{area}") or "daily"
        counts = pd.Series(new).value_counts()
        st.caption(" · ".join(f"{counts.get(c, 0)} {c}" for c in C.CADENCES))
        if st.form_submit_button("Save preferences", disabled=not operator()):
            prefs.topics = new
            try:
                prefs.save(operator(), DASH_DIR)
                st.success("Preferences applied")
            except C.ControlRefused as e:
                st.error(str(e))
    if not operator():
        st.caption("Enter your name in the sidebar to save.")


# ------------------------------------------------------------------ notes
def page_notes() -> None:
    header("Notes library", "Research questions and operating reminders · hash-chained, never edited in place")
    notes = C.Notes(DASH_DIR)
    allnotes = sorted(notes.all().values(), key=lambda n: n["created_at"], reverse=True)
    labels = sorted({lb for n in allnotes for lb in n.get("labels", [])})
    with st.expander("New note", expanded=not allnotes):
        with st.form("newnote", clear_on_submit=True):
            title = st.text_input("Title")
            body = st.text_area("Details")
            c = st.columns(4)
            lab = c[0].text_input("Labels (comma separated)")
            pri = c[1].selectbox("Priority", C.PRIORITIES, index=1)
            strat = c[2].selectbox("Strategy", ["—"] + sorted({D.FundConfig.load(p).strategy for p in configs().values()}))
            anchor = c[3].date_input("Anchor date (optional)", value=None)
            if st.form_submit_button("Create note", disabled=not operator()):
                try:
                    notes.create(title, operator(), body, [x.strip() for x in lab.split(",") if x.strip()], pri,
                                 None if strat == "—" else strat, anchor.isoformat() if anchor else None)
                    st.rerun()
                except C.ControlRefused as e:
                    st.error(str(e))
        if not operator():
            st.caption("Enter your name in the sidebar to create notes.")
    f = st.columns([3, 1, 1, 1])
    q = f[0].text_input("Search notes or labels", key="nq")
    status = f[1].selectbox("Status", ["Open", "Closed", "All"], key="nstatus")
    lab = f[2].selectbox("Label", ["All labels"] + labels, key="nlabel")
    pri = f[3].selectbox("Priority", ["All priorities", *C.PRIORITIES], key="npri")
    sel = [n for n in allnotes
           if (status == "All" or n["status"] == status.lower())
           and (lab == "All labels" or lab in n.get("labels", []))
           and (pri == "All priorities" or n["priority"] == pri)
           and (not q or q.lower() in (n["title"] + " " + n.get("body", "") + " " + " ".join(n.get("labels", []))).lower())]
    st.caption(f"{len(sel)} of {len(allnotes)} notes · "
               f"{sum(n['status'] == 'open' for n in allnotes)} open · {sum(n['status'] == 'closed' for n in allnotes)} closed")
    for n in sel:
        icon = "🟠" if n["status"] == "open" and n["priority"] == "High" else "🟢" if n["status"] == "open" else "⚪"
        with st.expander(f"{icon} {n['title']}  ·  {n['priority']}  ·  {n['created_at'][:10]}"):
            st.markdown(" ".join(chip(x) for x in n.get("labels", [])) +
                        chip(n.get("strategy") or "general") +
                        (chip(f"anchored {n['anchor_date']}") if n.get("anchor_date") else ""), unsafe_allow_html=True)
            st.write(n.get("body") or "")
            st.caption(f"by {n.get('by')} · updated {n['updated_at'][:19]} UTC · id {n['id']}")
            if operator():
                if n["status"] == "open" and st.button("Close", key=f"close_{n['id']}"):
                    notes.close(n["id"], operator())
                    st.rerun()
                if n["status"] == "closed" and st.button("Reopen", key=f"reopen_{n['id']}"):
                    notes.reopen(n["id"], operator())
                    st.rerun()


# ------------------------------------------------------------------ main
def main() -> None:
    st.set_page_config(page_title="quantfund", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if not configs():
        st.error(f"No strategy configs found in {CONFIGS_DIR.resolve()}")
        return
    sidebar()
    PAGES.update(desk=st.Page(page_desk, title="Desk", url_path="desk", default=True),
                 overview=st.Page(page_overview, title="Overview", url_path="overview"),
                 strategies=st.Page(page_strategies, title="Strategies", url_path="strategies"),
                 accounts=st.Page(page_accounts, title="Accounts", url_path="accounts"),
                 operations=st.Page(page_operations, title="Operations", url_path="operations"),
                 research=st.Page(page_research, title="Research", url_path="research"),
                 status=st.Page(page_status, title="Status", url_path="status"),
                 notes=st.Page(page_notes, title="Notes", url_path="notes"))
    pages = list(PAGES.values())
    st.navigation(pages, position="top").run()
    st.caption(f"quantfund · rendered {datetime.now(UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":  # streamlit runs the script as __main__; tests import the pages
    main()
