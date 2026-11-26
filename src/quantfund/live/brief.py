"""Operator daily brief (SPEC-15): one ranked list of what needs a human now.

Read-only by construction: no writer lock, no journal appends, no broker. Every item is derived from the sources of
truth (state journal, approvals journal, kill-switch latch, research lifecycle, qualification report, market data).
A check that cannot be evaluated becomes an ACT item rather than a silent skip.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import IntEnum
from pathlib import Path

import numpy as np
import pandas as pd

from quantfund.core.calendar import business_sessions, close_time_utc, is_session, previous_session
from quantfund.core.config import FundConfig
from quantfund.core.persist import AtomicJSON, Journal
from quantfund.data.panel import Panel
from quantfund.risk.killswitch import KillLevel

STALE_GRACE = timedelta(hours=3)  # post-close run must be done ~3h after the close (runbook watchdog, 00:30 UTC)
RECENT_SESSIONS = 20
DRY_RUN_RECENT = 5
APPROVAL_WARN_DAYS = 14
PROMOTION_SESSIONS = 60
DD_WATCH, DD_ACT = -0.05, -0.10  # runbook drawdown ladder: WATCH at -5%, REDUCE (human review) at -10%


class Severity(IntEnum):
    OK = 0
    INFO = 1
    WATCH = 2
    ACT = 3


@dataclass
class BriefItem:
    severity: Severity
    area: str
    title: str
    detail: str = ""
    command: str = ""

    def to_dict(self) -> dict:
        return {"severity": self.severity.name, "area": self.area, "title": self.title, "detail": self.detail,
                "command": self.command}


@dataclass
class Brief:
    as_of: pd.Timestamp
    generated_at: datetime
    strategy: str
    version: str
    config_hash: str
    kpis: dict = field(default_factory=dict)
    equity: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    items: list[BriefItem] = field(default_factory=list)

    @property
    def worst(self) -> Severity:
        return max((i.severity for i in self.items), default=Severity.OK)

    @property
    def counts(self) -> dict[str, int]:
        return {s.name: sum(1 for i in self.items if i.severity == s) for s in reversed(Severity)}

    def by_severity(self, *sev: Severity) -> list[BriefItem]:
        return [i for i in self.items if i.severity in sev]

    def to_dict(self) -> dict:
        return {"as_of": str(self.as_of.date()), "generated_at": self.generated_at.isoformat(),
                "strategy": self.strategy, "version": self.version, "config_hash": self.config_hash,
                "worst": self.worst.name, "counts": self.counts,
                "kpis": {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in self.kpis.items()},
                "items": [i.to_dict() for i in self.items]}


def expected_session(now: datetime) -> pd.Timestamp:
    """Latest session whose post-close run should already be complete at ``now``."""
    today = pd.Timestamp(now.astimezone(UTC).date())
    if is_session(today) and pd.Timestamp(now) >= close_time_utc(today) + STALE_GRACE:
        return today
    return previous_session(today)


class _Collector:
    def __init__(self):
        self.items: list[BriefItem] = []

    def add(self, sev: Severity, area: str, title: str, detail: str = "", command: str = "") -> None:
        self.items.append(BriefItem(sev, area, title, detail, command))


def _read_journal(path: Path, c: _Collector, label: str) -> list[dict]:
    """Validate and read a journal without creating anything; corruption is an ACT item."""
    if not path.exists():
        return []
    j = Journal.__new__(Journal)  # bypass __init__ (which mkdirs): strictly read-only
    j.path = path
    try:
        j.validate()
        return j.events()
    except Exception as e:  # noqa: BLE001 — any failure to read is itself the finding
        c.add(Severity.ACT, "system", f"{label} failed validation", str(e),
              "stop scheduled runs; inspect the file and restore from backup — never hand-edit a journal")
        return []


def _seq_after(events: list[dict], name: str, nth_last: int = 1) -> int:
    seqs = [e["seq"] for e in events if e["event"] == name]
    return seqs[-nth_last] if len(seqs) >= nth_last else 0


def build_brief(cfg: FundConfig, now: datetime | None = None, panel: Panel | None = None,
                as_of: str | pd.Timestamp | None = None, config_path: str | None = None,
                qualification_path: str | Path | None = "reports/qualification.json") -> Brief:
    now = now or datetime.now(UTC)
    exp = pd.Timestamp(as_of).normalize() if as_of is not None else expected_session(now)
    cf = f" --config {config_path}" if config_path else ""
    root = Path(cfg.state_dir)
    c = _Collector()
    b = Brief(as_of=exp, generated_at=now, strategy=cfg.strategy, version=cfg.version, config_hash=cfg.config_hash())

    # ---------------- system
    if (root / "HALT").exists():
        c.add(Severity.ACT, "system", "HALT sentinel is present: no run will start",
              (root / "HALT").read_text().strip()[:200], f"rm '{root / 'HALT'}'  # only once the cause is understood")
    ev = _read_journal(root / "journal.jsonl", c, "state journal")
    ks_path = root / "killswitch.json"
    try:
        ks = AtomicJSON(ks_path).read({"level": 0, "reason": "", "since": None}) if ks_path.exists() else {"level": 0}
        lvl = KillLevel(ks["level"])
        if lvl > KillLevel.CLEAR:
            c.add(Severity.ACT, "system", f"Kill switch latched at {lvl.name}",
                  f"{ks.get('reason', '')} (by {ks.get('by', '?')} since {ks.get('since', '?')})",
                  f'quantfund kill-reset --operator <you> --reason "<root cause>"{cf}')
        else:
            c.add(Severity.OK, "system", "Kill switch clear")
    except Exception as e:  # noqa: BLE001
        c.add(Severity.ACT, "system", "Kill-switch latch unreadable (treated as tripped)", str(e))

    # ---------------- runs
    completed = [e for e in ev if e["event"] == "run_completed"]
    equity = pd.Series({pd.Timestamp(e["payload"]["as_of"]): float(e["payload"]["nav_after"]) for e in completed},
                       dtype=float).sort_index()
    b.equity = equity
    last_done_seq = _seq_after(ev, "run_completed")
    if not completed:
        c.add(Severity.INFO, "run", "No completed run yet", f"state directory {root}",
              f"quantfund run-daily{cf} --dry-run")
    else:
        last = equity.index[-1]
        if last < exp:
            missed = business_sessions(last + pd.Timedelta(days=1), exp)
            c.add(Severity.ACT, "run", f"Missed {len(missed)} session(s): last completed run {last.date()}",
                  f"expected a completed run for {exp.date()}", f"quantfund run-daily{cf}")
        else:
            c.add(Severity.OK, "run", f"Last run completed for {last.date()}")
    halts = [e for e in ev if e["event"] == "run_halted" and e["seq"] > last_done_seq]
    if halts:
        h = halts[-1]["payload"]
        c.add(Severity.ACT, "run", f"Last run halted ({h.get('reason')}) on {h.get('as_of')}",
              h.get("error", "") or "see the preflight checks in decisions.jsonl",
              f"quantfund status{cf}  # then fix and re-run: quantfund run-daily{cf}")

    # ---------------- orders
    terminal = {"order_submitted", "order_rejected", "order_abandoned", "order_unknown_resolved"}
    done = {e["payload"]["coid"] for e in ev if e["event"] in terminal}
    pending = [e["payload"] for e in ev if e["event"] == "order_intent" and e["payload"]["coid"] not in done]
    if pending:
        c.add(Severity.ACT, "orders", f"{len(pending)} order(s) with unknown outcome",
              "intent recorded, result never confirmed: " + ", ".join(p["symbol"] for p in pending[:8]),
              f"quantfund run-daily{cf} --dry-run  # recovery asks the broker by client_order_id")
    recent_cut = _seq_after(ev, "run_started", RECENT_SESSIONS)
    cv = [e for e in ev if e["event"] == "contract_violation" and e["seq"] > recent_cut]
    if cv:
        c.add(Severity.ACT, "orders", f"{len(cv)} broker contract violation(s) in the last {RECENT_SESSIONS} sessions",
              cv[-1]["payload"].get("error", ""), "escalate to the broker adapter owner before re-enabling")
    last_start = _seq_after(ev, "run_started")
    rej = [e["payload"] for e in ev if e["event"] == "order_rejected" and e["seq"] > last_start]
    if rej:
        c.add(Severity.WATCH, "orders", f"{len(rej)} order(s) rejected in the last run", rej[-1].get("reason", ""))
    submitted = {e["payload"]["coid"] for e in ev if e["event"] == "order_submitted"}
    closed = {e["payload"]["coid"] for e in ev if e["event"] == "order_closed"}
    working = submitted - closed
    if working:
        c.add(Severity.INFO, "orders", f"{len(working)} order(s) working at the venue",
              "market-on-open orders settle at the next open; unfilled remainders expire")

    # ---------------- risk
    breaks = [e for e in ev if e["event"] == "recon_break"]
    if breaks and breaks[-1]["seq"] > last_done_seq:
        c.add(Severity.ACT, "risk", "Positions do not reconcile with the broker", breaks[-1]["payload"].get("summary", ""),
              f"quantfund status{cf}  # compare with the broker statement before any reset")
    elif [e for e in breaks if e["seq"] > recent_cut]:
        c.add(Severity.WATCH, "risk", f"Reconciliation break in the last {RECENT_SESSIONS} sessions (since cleared)",
              breaks[-1]["payload"].get("summary", ""))
    else:
        c.add(Severity.OK, "risk", "No reconciliation breaks on record")
    rb = [e for e in ev if e["event"] == "rule_breach"]
    live_b = [e["payload"] for e in rb if not e["payload"].get("dry_run") and e["seq"] > last_done_seq]
    dry_b = [e["payload"] for e in rb if e["payload"].get("dry_run") and e["seq"] > _seq_after(ev, "run_started", DRY_RUN_RECENT)]
    for p in live_b[-3:]:
        c.add(Severity.ACT, "risk", f"Risk rule tripped: {p['rule']} → {p['action']}", p.get("detail", ""),
              f"review, then quantfund kill-reset --operator <you> --reason \"...\"{cf}")
    for p in dry_b[-3:]:
        c.add(Severity.WATCH, "risk", f"Risk rule would have tripped (dry run): {p['rule']} → {p['action']}",
              p.get("detail", ""))
    if len(equity) >= 1:
        nav = float(equity.iloc[-1])
        dd = float(nav / equity.cummax().iloc[-1] - 1)
        day_ret = float(equity.iloc[-1] / equity.iloc[-2] - 1) if len(equity) > 1 else 0.0
        b.kpis.update(nav=nav, day_pnl=float(nav - equity.iloc[-2]) if len(equity) > 1 else 0.0, day_ret=day_ret,
                      drawdown=dd)
        if dd <= DD_ACT:
            c.add(Severity.ACT, "risk", f"Drawdown {dd:.1%}: human review required (runbook REDUCE level)",
                  "check VIX / cross-asset confirmation before acting (drawdown-rule paradox)")
        elif dd <= DD_WATCH:
            c.add(Severity.WATCH, "risk", f"Drawdown {dd:.1%} (runbook WATCH level)")
        if day_ret <= 0.5 * cfg.rules.daily_loss:
            c.add(Severity.WATCH, "risk", f"Last session return {day_ret:.2%}",
                  f"half of the daily-loss rule ({cfg.rules.daily_loss:.0%})")
    b.kpis["sessions"] = len(completed)
    b.kpis["working_orders"] = len(working)

    # ---------------- governance
    a_ev = _read_journal(root / "approvals.jsonl", c, "approvals journal")
    approval = None
    for e in a_ev:
        approval = e["payload"]["approval"] if e["event"] == "approval_granted" else (None if e["event"] == "approval_revoked" else approval)
    required = cfg.governance.require_approval or (approval or {}).get("stage") == "live"
    miss_sev = Severity.ACT if required else Severity.WATCH
    if approval is None:
        if required:
            c.add(Severity.ACT, "governance", "No current approval: the runner will refuse to trade",
                  "", f"quantfund approve --stage paper --by <you> --days 90{cf}")
        else:
            c.add(Severity.INFO, "governance", "No approval on file (not required for this stage)")
    else:
        exp_at = pd.Timestamp(approval["expires_at"])
        left = (exp_at - pd.Timestamp(now)).total_seconds() / 86400
        if approval["config_hash"] != cfg.config_hash():
            c.add(miss_sev, "governance", "Config changed since the approval",
                  f"approved {approval['config_hash']} ≠ current {cfg.config_hash()}",
                  f"re-approve: quantfund approve --stage {approval['stage']} --by <you>{cf}")
        elif left <= 0:
            c.add(miss_sev, "governance", f"Approval expired {exp_at.date()}", "",
                  f"quantfund approve --stage {approval['stage']} --by <you>{cf}")
        elif left <= APPROVAL_WARN_DAYS:
            c.add(Severity.WATCH, "governance", f"Approval expires in {left:.0f} days ({exp_at.date()})", "",
                  f"quantfund approve --stage {approval['stage']} --by <you>{cf}")
        else:
            c.add(Severity.OK, "governance", f"{approval['stage'].upper()} approval valid for {left:.0f} days",
                  f"by {approval['approved_by']}")
    c.add(Severity.INFO, "governance", f"Forward sessions: {len(completed)} of {PROMOTION_SESSIONS} for promotion",
          "", f"quantfund promotion --stage paper{cf}" if len(completed) >= PROMOTION_SESSIONS else "")
    qp = Path(qualification_path) if qualification_path else None
    if qp is not None and qp.exists():
        try:
            q = json.loads(qp.read_text())
            if q.get("passed") and q.get("config_hash") == cfg.config_hash():
                c.add(Severity.OK, "governance", "Qualification report passed for this config", f"sha256 {q['sha256'][:12]}")
            else:
                why = "failed" if not q.get("passed") else "was for a different config"
                fails = [x["name"] for x in q.get("checks", []) if not x.get("ok")]
                c.add(Severity.WATCH, "governance", f"Qualification report {why}",
                      ("failing: " + ", ".join(fails[:5])) if fails else "", f"quantfund qualify{cf}")
        except Exception as e:  # noqa: BLE001
            c.add(Severity.WATCH, "governance", "Qualification report unreadable", str(e))

    # ---------------- research
    if cfg.research.prereg and Path(cfg.research.prereg).exists():
        from quantfund.research.lifecycle import Prereg

        family = Prereg.load(cfg.research.prereg).family
        l_ev = _read_journal(Path(cfg.research.lifecycle_dir) / "lifecycle.jsonl", c, "research lifecycle journal")
        fam = [e for e in l_ev if e["payload"].get("family") == family]
        doneh = [e for e in fam if e["event"] == "holdout_completed"]
        if doneh:
            state = "HOLDOUT_PASSED" if doneh[-1]["payload"]["passed"] else "HOLDOUT_FAILED"
        elif any(e["event"] == "holdout_started" for e in fam):
            state = "HOLDOUT_FAILED"
        else:
            state = "LOCKED" if any(e["event"] == "locked" for e in fam) else "DEVELOPMENT"
        if cfg.governance.require_research_lock and state != "HOLDOUT_PASSED":
            c.add(Severity.ACT, "research", f"Research family {family} is {state}; live approval needs HOLDOUT_PASSED")
        elif state == "HOLDOUT_FAILED":
            m = doneh[-1]["payload"].get("metrics", {}) if doneh else {}
            c.add(Severity.WATCH, "research", f"Research family {family} failed its holdout: do not promote",
                  f"holdout Sharpe {m['sharpe']:.2f}" if "sharpe" in m else "holdout consumed without a result")
        elif state == "HOLDOUT_PASSED":
            c.add(Severity.OK, "research", f"Research family {family} passed its holdout")
        else:
            c.add(Severity.INFO, "research", f"Research family {family} is {state}",
                  "holdout pending" if state == "LOCKED" else "development: no lock yet",
                  f"quantfund holdout{cf}" if state == "LOCKED" else "")

    # ---------------- market data, costs, book (need a panel)
    if panel is not None and len(panel):
        last_bar = panel.dates[-1]
        if last_bar < exp:
            c.add(Severity.ACT, "data", f"Market data stale: latest bar {last_bar.date()}",
                  f"need {exp.date()}", f"quantfund data{cf}")
        else:
            c.add(Severity.OK, "data", f"Market data current to {last_bar.date()}")
        fills = [e for e in ev if e["event"] == "fill"]
        if fills:
            from quantfund.execution.tca import tca_from_journal, tca_summary
            from quantfund.pipeline import cost_model

            s = tca_summary(tca_from_journal(ev, panel.field("open"), cost_model(cfg)), cost_model(cfg))
            ratio = s.get("realised_model_ratio", float("nan"))
            b.kpis["cost_ratio"] = ratio
            if s.get("recalibrate"):
                c.add(Severity.WATCH, "costs", f"Realised costs are {ratio:.2f}× the model over {s['n_fills']} fills",
                      f"impact η estimate {s['eta_hat']:.3f} vs model {s['eta_model']:.3f}", f"quantfund tca{cf}")
            else:
                c.add(Severity.INFO, "costs", f"{s['n_fills']} fills; realised/model cost {ratio:.2f}",
                      "fewer than 20 fills: not yet conclusive" if s["n_fills"] < 20 else "")
        try:
            snap = AtomicJSON(root / "book.json").load()
        except Exception as e:  # noqa: BLE001
            c.add(Severity.ACT, "system", "Positions snapshot (book.json) failed validation", str(e))
            snap = None
        pos = {k: int(v) for k, v in (snap[0]["positions"] if snap else {}).items() if v}
        b.kpis["positions"] = len(pos)
        if pos:
            closes = panel.field("close")
            px = closes.loc[:exp].ffill().iloc[-1] if len(closes.loc[:exp]) else closes.iloc[-1]
            val = pd.Series({s: q * float(px.get(s, np.nan)) for s, q in pos.items()}).dropna()
            nav = b.kpis.get("nav") or float(val.abs().sum()) or 1.0
            w = val / nav
            b.kpis.update(gross=float(w.abs().sum()), net=float(w.sum()))
            top = w.abs().idxmax()
            sev = Severity.WATCH if abs(w[top]) > cfg.limits.max_weight else Severity.INFO
            c.add(sev, "book", f"{len(pos)} positions · gross {w.abs().sum():.0%} · net {w.sum():+.0%}",
                  f"largest {top} {w[top]:+.1%} (limit {cfg.limits.max_weight:.0%})")

    order = {s: i for i, s in enumerate(("system", "run", "orders", "risk", "governance", "research", "data",
                                         "costs", "book"))}
    b.items = sorted(c.items, key=lambda i: (-int(i.severity), order.get(i.area, 99)))
    return b


# ---------------------------------------------------------------- HTML rendering (self-contained, no external assets)

_SEV_LABEL = {Severity.ACT: "Act now", Severity.WATCH: "Watch", Severity.INFO: "Info", Severity.OK: "OK"}


def _spark(eq: pd.Series, w: int = 560, h: int = 90) -> str:
    if len(eq) < 2:
        return '<p class="muted">Equity curve appears after two completed runs.</p>'
    y = eq.to_numpy(float)
    lo, hi = y.min(), y.max()
    span = (hi - lo) or 1.0
    xs = np.linspace(4, w - 4, len(y))
    ys = h - 6 - (y - lo) / span * (h - 12)
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys, strict=True))
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="equity curve">'
            f'<polyline points="{pts}" fill="none" stroke="var(--accent)" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/></svg>')


def _fmt_kpi(k: str, v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if k in ("nav", "day_pnl"):
        return f"{v:+,.0f}" if k == "day_pnl" else f"{v:,.0f}"
    if k in ("day_ret", "drawdown", "net"):
        return f"{v:+.2%}"
    if k == "gross":
        return f"{v:.0%}"
    if k == "cost_ratio":
        return f"{v:.2f}×"
    return str(v)


def render_html(b: Brief) -> str:
    e = html.escape
    labels = {"nav": "NAV", "day_pnl": "Day P&L", "day_ret": "Day return", "drawdown": "Drawdown",
              "sessions": "Sessions", "working_orders": "Working orders", "positions": "Positions",
              "gross": "Gross", "net": "Net", "cost_ratio": "Cost vs model"}
    kpis = "".join(f'<div class="kpi"><div class="k">{labels.get(k, k)}</div><div class="v">{_fmt_kpi(k, v)}</div></div>'
                   for k, v in b.kpis.items())

    def rows(items):
        out = []
        for i in items:
            cmd = f'<code>{e(i.command)}</code>' if i.command else ""
            det = f'<div class="det">{e(i.detail)}</div>' if i.detail else ""
            out.append(f'<li class="item s{i.severity.name}"><span class="pill">{_SEV_LABEL[i.severity]}</span>'
                       f'<span class="area">{e(i.area)}</span><div class="body"><div class="title">{e(i.title)}</div>'
                       f'{det}{cmd}</div></li>')
        return "".join(out)

    queue = b.by_severity(Severity.ACT, Severity.WATCH)
    status = {Severity.ACT: "Action needed", Severity.WATCH: "Watch items", Severity.INFO: "All clear",
              Severity.OK: "All clear"}[b.worst]
    counts = " · ".join(f"{n} {s.lower()}" for s, n in b.counts.items() if n)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Daily Brief</title>
<style>
:root{{--bg:#f7f7f5;--card:#fff;--ink:#1c1c1a;--muted:#6b6b66;--line:#e4e3de;--accent:#2f6fde;
--act:#c4372d;--act-bg:#fbe9e7;--watch:#a86200;--watch-bg:#fdf1dc;--info:#3d5a80;--info-bg:#e8eef6;--ok:#2e7d4f;--ok-bg:#e5f3ea}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#141413;--card:#1d1d1b;--ink:#ecebe6;
--muted:#9b9a94;--line:#2e2e2b;--accent:#6ea0ff;--act:#ff7b6e;--act-bg:#3a1f1c;--watch:#f0b45a;--watch-bg:#382a14;
--info:#9fb7d9;--info-bg:#1f2834;--ok:#6fcf97;--ok-bg:#1a2e22}}}}
:root[data-theme="dark"]{{--bg:#141413;--card:#1d1d1b;--ink:#ecebe6;--muted:#9b9a94;--line:#2e2e2b;--accent:#6ea0ff;
--act:#ff7b6e;--act-bg:#3a1f1c;--watch:#f0b45a;--watch-bg:#382a14;--info:#9fb7d9;--info-bg:#1f2834;--ok:#6fcf97;--ok-bg:#1a2e22}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
main{{max-width:880px;margin:0 auto;padding:28px 16px 48px}}h1{{font-size:24px;margin:0}}
h2{{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:28px 0 10px}}
.sub{{color:var(--muted);font-size:13px}}.status{{display:inline-block;margin-top:10px;padding:3px 10px;border-radius:999px;
font-weight:600;font-size:13px}}.status.ACT{{background:var(--act-bg);color:var(--act)}}
.status.WATCH{{background:var(--watch-bg);color:var(--watch)}}.status.INFO,.status.OK{{background:var(--ok-bg);color:var(--ok)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:12px}}
.kpi .k{{font-size:12px;color:var(--muted)}}.kpi .v{{font-size:18px;font-weight:600;font-variant-numeric:tabular-nums}}
ul{{list-style:none;margin:0;padding:0}}.item{{display:grid;grid-template-columns:78px 86px 1fr;gap:10px;align-items:start;
padding:12px 14px;border-bottom:1px solid var(--line)}}.item:last-child{{border-bottom:0}}
.pill{{font-size:11px;font-weight:700;text-transform:uppercase;padding:2px 8px;border-radius:999px;text-align:center}}
.sACT .pill{{background:var(--act-bg);color:var(--act)}}.sWATCH .pill{{background:var(--watch-bg);color:var(--watch)}}
.sINFO .pill{{background:var(--info-bg);color:var(--info)}}.sOK .pill{{background:var(--ok-bg);color:var(--ok)}}
.area{{font-size:12px;color:var(--muted);padding-top:2px}}.title{{font-weight:600}}.det{{color:var(--muted);font-size:13px}}
code{{display:inline-block;margin-top:6px;font:12px/1.4 ui-monospace,Menlo,monospace;background:var(--bg);
border:1px solid var(--line);border-radius:6px;padding:3px 7px;word-break:break-all}}
.muted{{color:var(--muted)}}footer{{margin-top:28px;font-size:12px;color:var(--muted)}}
@media (max-width:560px){{.item{{grid-template-columns:1fr}}.area{{padding:0}}}}
</style></head><body><main>
<h1>Daily brief · {e(b.strategy)} {e(b.version)}</h1>
<div class="sub">Session {b.as_of.date()} · generated {b.generated_at.strftime('%Y-%m-%d %H:%M UTC')} · config {e(b.config_hash)}</div>
<div class="status {b.worst.name}">{status}</div> <span class="sub">{e(counts)}</span>
<h2>Key numbers</h2><div class="card"><div class="kpis">{kpis}</div><div style="margin-top:12px">{_spark(b.equity)}</div></div>
<h2>Action queue</h2><div class="card" style="padding:0">{'<ul>' + rows(queue) + '</ul>' if queue else '<p style="padding:14px;margin:0" class="muted">Nothing needs attention.</p>'}</div>
<h2>Context</h2><div class="card" style="padding:0"><ul>{rows(b.by_severity(Severity.INFO))}</ul></div>
<h2>Checked and fine</h2><div class="card" style="padding:0"><ul>{rows(b.by_severity(Severity.OK))}</ul></div>
<footer>Read-only view derived from the journal, approvals, kill switch, research lifecycle and market data (SPEC-15).</footer>
</main></body></html>"""
