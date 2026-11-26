"""Daily live runner (SPEC-06 §06.8; Hands-On ch17-18, ML4T ch25).

Order of operations (02_architecture §2.5):
  calendar gate -> idempotency gate -> shutdown check -> preflight (fail closed) -> SAME strategy function
  as the backtest -> overlay -> targets -> orders -> pre-trade checks -> [dry-run stops here] -> submit ->
  persist decision -> notify (a notification failure never loses the decision).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from quantfund.core.calendar import close_time_utc, is_session
from quantfund.core.config import FundConfig
from quantfund.data.panel import Panel
from quantfund.data.validate import validate_panel
from quantfund.execution.broker import Broker
from quantfund.execution.journal import reconcile
from quantfund.execution.orders import targets_to_orders
from quantfund.execution.pretrade import check_orders
from quantfund.pipeline import compute_scores, construction, overlay
from quantfund.portfolio.construction import scores_to_weights
from quantfund.risk.killswitch import KillLevel, KillSwitch


@dataclass
class PreflightReport:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append((name, bool(ok), detail))

    @property
    def ok(self) -> bool:
        return all(c[1] for c in self.checks)

    def __str__(self) -> str:
        return "\n".join(f"  [{'PASS' if ok else 'FAIL'}] {n}: {d}" for n, ok, d in self.checks)


@dataclass
class RunOutcome:
    status: str  # skipped_non_session | skipped_already_logged | shutdown | halted_preflight | hold | traded | dry_run
    as_of: str
    detail: dict = field(default_factory=dict)


class StateStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.decisions = self.root / "decisions.jsonl"
        self.positions_file = self.root / "positions.json"
        self.equity_file = self.root / "equity.jsonl"
        self.killswitch = KillSwitch(self.root / "killswitch.json")

    def logged_dates(self) -> set[str]:
        if not self.decisions.exists():
            return set()
        return {json.loads(line)["as_of"] for line in self.decisions.read_text().splitlines() if line.strip()}

    def append_decision(self, rec: dict) -> None:
        with self.decisions.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def last_positions(self) -> dict[str, int] | None:
        return json.loads(self.positions_file.read_text()) if self.positions_file.exists() else None

    def save_positions(self, pos: dict[str, int]) -> None:
        self.positions_file.write_text(json.dumps(pos, sort_keys=True))

    def equity_history(self) -> pd.Series:
        if not self.equity_file.exists():
            return pd.Series(dtype=float)
        rows = [json.loads(line) for line in self.equity_file.read_text().splitlines() if line.strip()]
        return pd.Series({pd.Timestamp(r["date"]): r["nav"] for r in rows}).sort_index()

    def append_equity(self, date: str, nav: float) -> None:
        with self.equity_file.open("a") as f:
            f.write(json.dumps({"date": date, "nav": nav}) + "\n")


def preflight(panel: Panel, as_of: pd.Timestamp, broker: Broker, state: StateStore, cfg: FundConfig) -> PreflightReport:
    rep = PreflightReport()
    last = panel.dates[-1] if len(panel) else None
    rep.add("data_fresh", last is not None and last == as_of.normalize(), f"latest bar {last} vs as_of {as_of.date()}")
    q = validate_panel(panel.between(start=as_of - pd.Timedelta(days=400)))
    rep.add("data_valid", q.ok, q.summary())
    rep.add("broker_connected", broker.is_connected(), "")
    prev = state.last_positions()
    if prev is None:
        rep.add("positions_reconcile", True, "first run: no persisted state")
    else:
        breaks = reconcile(prev, broker.positions())
        rep.add("positions_reconcile", not breaks, f"{len(breaks)} breaks" + (f": {breaks[:3]}" if breaks else ""))
    lvl = state.killswitch.level
    rep.add("kill_switch", lvl in (KillLevel.CLEAR, KillLevel.FLATTEN), f"level={lvl.name}")
    rep.add("config_hash", True, cfg.config_hash())
    return rep


def run_daily(
    cfg: FundConfig,
    panel: Panel,
    broker: Broker,
    as_of: str | pd.Timestamp,
    dry_run: bool = False,
    force: bool = False,
    notifier: Callable[[str], None] | None = None,
    printer: Callable[[str], None] = print,
) -> RunOutcome:
    as_of = pd.Timestamp(as_of).normalize()
    d = str(as_of.date())
    state = StateStore(cfg.state_dir)

    if not force and not is_session(as_of):
        return RunOutcome("skipped_non_session", d)
    if not force and d in state.logged_dates():
        return RunOutcome("skipped_already_logged", d)
    if state.killswitch.level >= KillLevel.SHUTDOWN:
        return RunOutcome("shutdown", d, state.killswitch.status())

    view = panel.as_of(close_time_utc(as_of) + pd.Timedelta(hours=2))  # everything known by the run time
    report = preflight(view, as_of, broker, state, cfg)
    base = {"as_of": d, "config_hash": cfg.config_hash(), "strategy": cfg.strategy, "version": cfg.version,
            "forced": force, "run_at": datetime.now(UTC).isoformat(),
            "preflight": [list(c) for c in report.checks]}

    if not report.ok:
        outcome = RunOutcome("halted_preflight", d, {"preflight": str(report)})
        if not dry_run:
            state.append_decision({**base, "status": outcome.status})
        _notify(notifier, f"[{cfg.name}] {d} HALTED preflight\n{report}")
        printer(f"PREFLIGHT FAILED\n{report}")
        return outcome

    close = view.field("close").loc[as_of]
    if hasattr(broker, "set_prices"):
        broker.set_prices(close.dropna().to_dict())
    nav = broker.nav() if hasattr(broker, "nav") else broker.cash()
    kill = state.killswitch.level

    # ---- identical strategy + construction code as the backtest
    scores = compute_scores(view, cfg)
    rets = view.field("close", adjusted=True).pct_change()
    targets_all = scores_to_weights(scores, rets, construction(cfg))
    row = targets_all.loc[as_of]
    eq_hist = pd.concat([state.equity_history(), pd.Series({as_of: nav})])
    ov = overlay(cfg)
    mult = ov(eq_hist[~eq_hist.index.duplicated(keep="last")]) if ov else 1.0

    if kill == KillLevel.FLATTEN:
        target = pd.Series(0.0, index=close.index)
        status = "flatten"
    elif row.isna().all():
        target = None
        status = "hold"
    else:
        target = row.fillna(0.0) * mult
        status = "trade"

    orders, checks = [], []
    if target is not None:
        orders = targets_to_orders(target, broker.positions(), close, nav, cfg.strategy, d, cfg.version)
        checks = check_orders(orders, broker.positions(), close, nav, cfg.limits, kill)
    accepted = [c.order for c in checks if c.accepted]
    rejected = [{"symbol": c.order.symbol, "qty": c.order.signed_qty, "reason": c.reason} for c in checks if not c.accepted]

    summary = {"status": status, "nav": nav, "gross_multiplier": mult, "n_orders": len(orders),
               "n_accepted": len(accepted), "rejected": rejected,
               "targets": {k: round(float(v), 6) for k, v in (target if target is not None else pd.Series()).items() if v},
               "orders": [{"id": o.client_order_id, "symbol": o.symbol, "qty": o.signed_qty, "ref_price": o.ref_price}
                          for o in accepted]}
    if dry_run:
        printer(json.dumps({**base, **summary}, indent=2, default=str))
        return RunOutcome("dry_run", d, summary)

    for o in accepted:
        broker.submit(o)
    state.save_positions(broker.positions())
    nav_after = broker.nav() if hasattr(broker, "nav") else broker.cash()
    state.append_equity(d, nav_after)
    state.append_decision({**base, **summary, "nav_after": nav_after})  # BEFORE notifying
    _notify(notifier, f"[{cfg.name}] {d} {status}: {len(accepted)} orders, {len(rejected)} rejected, NAV {nav_after:,.0f}")
    return RunOutcome("traded" if accepted else status, d, summary)


def _notify(notifier, msg: str) -> None:
    if notifier is None:
        return
    try:
        notifier(msg)
    except Exception as e:  # a failed alert must never lose the decision (Hands-On ch17)
        print(f"notification failed: {e!r}")
