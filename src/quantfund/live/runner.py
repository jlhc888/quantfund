"""Daily live runner, journal-first (SPEC-06 §06.8 as amended by SPEC-08 §08.1-08.5).

Invariant: no broker side effect without a durable prior record, and no record claiming a side effect
that did not happen. Per run (contract C6):

  HALT sentinel / calendar / idempotency (keyed on run_completed) / SHUTDOWN
  -> WriterLock -> journal.validate() -> RECOVERY (resolve every order_intent without a result via
     broker.get_order) -> ingest new fills -> fill-aware reconciliation -> preflight (fail closed)
  -> run_started, preflight_completed
  -> SAME strategy + construction code as the backtest -> overlay -> orders (vs positions + working orders)
  -> pre-trade checks (working orders reserved) -> [dry run stops here, writes nothing]
  -> decision_computed -> per order: order_intent -> broker.submit -> order_submitted | order_unknown
  -> snapshot (atomic) -> run_completed -> decisions.jsonl (derived view) -> notify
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
from quantfund.core.persist import AtomicJSON, CorruptStateError, Journal, WriterLock
from quantfund.data.panel import Panel
from quantfund.data.validate import validate_panel
from quantfund.execution.broker import (
    CLOSED_STATES,
    Broker,
    BrokerContractError,
    BrokerRejected,
    StaleSnapshot,
    checked_submit,
)
from quantfund.execution.orders import Fill, targets_to_orders
from quantfund.execution.pretrade import check_orders
from quantfund.execution.reconcile import ReconReport, reconcile_book
from quantfund.execution.tca import fill_tca
from quantfund.live.governance import ApprovalStore, approval_required, check_approval
from quantfund.pipeline import compute_scores, compute_targets, cost_model, overlay
from quantfund.risk.killswitch import KillLevel, KillSwitch
from quantfund.risk.rules import RiskContext, default_rules, evaluate_rules

TERMINAL_ORDER_EVENTS = ("order_submitted", "order_rejected", "order_abandoned")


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
    # skipped_non_session | skipped_already_logged | halt_sentinel | shutdown | halted_corrupt_state |
    # halted_recovery | halted_preflight | submit_error | hold | flatten | traded | dry_run
    status: str
    as_of: str
    detail: dict = field(default_factory=dict)


def fill_key(f: Fill) -> str:
    return f"{f.client_order_id}|{f.time}|{f.qty}"


class StateStore:
    """All runner state. The journal is the source of truth; everything else is derived or atomic."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = Journal(self.root / "journal.jsonl")
        self.book = AtomicJSON(self.root / "book.json")  # positions snapshot confirmed at run_completed
        self.decisions = self.root / "decisions.jsonl"  # human-readable derived view
        self.killswitch = KillSwitch(self.root / "killswitch.json")
        self.halt_file = self.root / "HALT"
        self.approvals = ApprovalStore(self.root)

    # ---- journal views
    def completed_dates(self) -> set[str]:
        return {e["payload"]["as_of"] for e in self.journal.events("run_completed")}

    def equity_history(self) -> pd.Series:
        rows = {pd.Timestamp(e["payload"]["as_of"]): e["payload"]["nav_after"] for e in self.journal.events("run_completed")}
        return pd.Series(rows, dtype=float).sort_index()

    def pending_intents(self) -> list[dict]:
        done = {e["payload"]["coid"] for ev in TERMINAL_ORDER_EVENTS + ("order_unknown_resolved",)
                for e in self.journal.events(ev)}
        return [e["payload"] for e in self.journal.events("order_intent") if e["payload"]["coid"] not in done]

    def submitted_coids(self) -> set[str]:
        return {e["payload"]["coid"] for e in self.journal.events("order_submitted")}

    def ingested_fill_keys(self) -> set[str]:
        return {e["payload"]["key"] for e in self.journal.events("fill")}

    def filled_coids(self) -> set[str]:
        return {e["payload"]["coid"] for e in self.journal.events("fill")}

    def closed_coids(self) -> set[str]:
        """Orders the broker reported as no longer working (filled, expired, cancelled, rejected)."""
        return {e["payload"]["coid"] for e in self.journal.events("order_closed")}

    def snapshot(self) -> dict[str, int] | None:
        got = self.book.load()
        return got[0]["positions"] if got else None

    def last_positions(self) -> dict[str, int] | None:  # backwards-compatible name
        return self.snapshot()

    def append_decision(self, rec: dict) -> None:
        with self.decisions.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def _journal_fill(state: StateStore, f: Fill, included_in_snapshot: bool) -> None:
    state.journal.append("fill", key=fill_key(f), coid=f.client_order_id, symbol=f.symbol, qty=f.qty,
                         price=f.price, commission=f.commission, time=f.time, included_in_snapshot=included_in_snapshot,
                         currency=f.currency, commission_currency=f.commission_currency, venue=f.venue)


def recover(state: StateStore, broker: Broker, write: bool = True) -> tuple[bool, list[str]]:
    """Resolve every order_intent that has no result. Never guess: ask the broker by client_order_id."""
    notes = []
    for intent in state.pending_intents():
        if not broker.is_connected():
            return False, ["broker unreachable while intents are unresolved"]
        rec = broker.get_order(intent["coid"])
        if rec is not None:
            notes.append(f"{intent['coid']}: found at broker -> submitted (recovered)")
            if write:
                state.journal.append("order_submitted", coid=intent["coid"], recovered=True)
        else:
            notes.append(f"{intent['coid']}: not at broker -> abandoned")
            if write:
                state.journal.append("order_abandoned", coid=intent["coid"])
    return True, notes


def reconcile_state(state: StateStore, broker: Broker, ca_symbols: set[str] = frozenset()
                    ) -> tuple[ReconReport | None, list[Fill], dict[str, str]]:
    """Belief (snapshot + new fills + orders we believe are working) vs report. Orders that the broker now reports
    closed (filled / expired at the open / cancelled) are learned here so they are not counted as missing."""
    snap = state.snapshot()
    seen = state.ingested_fill_keys()
    new_fills = [f for f in broker.fills() if fill_key(f) not in seen]
    closed_before = state.closed_coids()
    closed_now: dict[str, str] = {}
    for coid in state.submitted_coids() - closed_before:
        rec = broker.get_order(coid)
        if rec is not None and rec.state in CLOSED_STATES:
            closed_now[coid] = rec.state
    if snap is None:
        return None, new_fills, closed_now  # first run: nothing to reconcile against
    try:
        positions, open_ids = broker.positions(), {o.client_order_id for o in broker.open_orders()}
    except StaleSnapshot as e:
        return ReconReport(False, notes=[f"stale snapshot: {e}"]), new_fills, closed_now
    rep = reconcile_book(snap, new_fills, positions, open_ids, state.submitted_coids(),
                         closed_before | set(closed_now) | state.filled_coids(), ca_symbols)
    return rep, new_fills, closed_now


def preflight(panel: Panel, as_of: pd.Timestamp, broker: Broker, state: StateStore, cfg: FundConfig,
              recon: ReconReport | None = None, approval: tuple[bool, str] | None = None,
              production: tuple[bool, str] | None = None) -> PreflightReport:
    rep = PreflightReport()
    last = panel.dates[-1] if len(panel) else None
    rep.add("data_fresh", last is not None and last == as_of.normalize(), f"latest bar {last} vs as_of {as_of.date()}")
    q = validate_panel(panel.between(start=as_of - pd.Timedelta(days=400)))
    rep.add("data_valid", q.ok, q.summary())
    if cfg.data.canaries:  # SPEC-09 §09.9: known instruments must print inside a sane range
        from quantfund.data.validate import canary_check

        bad = canary_check(panel, cfg.data.canaries, as_of)
        rep.add("canaries", not bad, "; ".join(i.detail for i in bad[:3]) or f"{len(cfg.data.canaries)} in range")
    rep.add("broker_connected", broker.is_connected(), "")
    if recon is None:
        rep.add("positions_reconcile", True, "first run: no confirmed snapshot")
    else:
        rep.add("positions_reconcile", recon.clean, recon.summary())
    lvl = state.killswitch.level
    rep.add("kill_switch", lvl in (KillLevel.CLEAR, KillLevel.FLATTEN), f"level={lvl.name}")
    if approval is not None:
        rep.add("approval_valid", approval[0], approval[1])
    if production is not None:  # SPEC-19 §19.5: trade only the config the production pointer names
        rep.add("production_version", production[0], production[1])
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

    if state.halt_file.exists():  # out-of-band stop that works when everything else is broken
        return RunOutcome("halt_sentinel", d)
    if not force and not is_session(as_of):
        return RunOutcome("skipped_non_session", d)
    try:
        state.journal.validate()
        if not force and d in state.completed_dates():
            return RunOutcome("skipped_already_logged", d)
        if state.killswitch.level >= KillLevel.SHUTDOWN:
            return RunOutcome("shutdown", d, state.killswitch.status())
    except CorruptStateError as e:
        printer(f"CORRUPT STATE: {e}")
        return RunOutcome("halted_corrupt_state", d, {"error": str(e)})

    if dry_run:  # read-only: no lock, no journal writes
        return _run_locked(cfg, panel, broker, as_of, d, state, True, force, notifier, printer)
    with WriterLock(state.root):
        return _run_locked(cfg, panel, broker, as_of, d, state, False, force, notifier, printer)


def _run_locked(cfg, panel, broker, as_of, d, state: StateStore, dry_run, force, notifier, printer) -> RunOutcome:
    write = not dry_run
    ok, notes = recover(state, broker, write=write)
    if not ok:
        printer("RECOVERY BLOCKED: " + "; ".join(notes))
        return RunOutcome("halted_recovery", d, {"notes": notes})

    view = panel.as_of(close_time_utc(as_of) + pd.Timedelta(hours=2))  # everything known by the run time
    adj = view.field("adj_factor")
    ca = set(adj.columns[(adj.diff().abs().iloc[-1:] > 0).any()]) if len(adj) > 1 else set()
    recon, new_fills, closed_now = reconcile_state(state, broker, ca)
    approval = None
    approved = None
    if approval_required(cfg, broker):
        ok_a, detail_a, approved = check_approval(state.approvals, cfg, broker)
        approval = (ok_a, detail_a)
    from quantfund.live.production import production_check

    report = preflight(view, as_of, broker, state, cfg, recon, approval, production_check(cfg, broker, state.root))
    base = {"as_of": d, "config_hash": cfg.config_hash(), "strategy": cfg.strategy, "version": cfg.version,
            "forced": force, "run_at": datetime.now(UTC).isoformat(), "preflight": [list(c) for c in report.checks]}

    if write:
        for f in new_fills:
            if recon is None or f not in recon.unexplained_fills:
                _journal_fill(state, f, included_in_snapshot=False)
        for coid, st_ in closed_now.items():
            state.journal.append("order_closed", coid=coid, state=st_)
        state.journal.append("run_started", as_of=d, config_hash=base["config_hash"], forced=force)
        state.journal.append("preflight_completed", as_of=d, ok=report.ok, checks=base["preflight"])

    if not report.ok:
        outcome = RunOutcome("halted_preflight", d, {"preflight": str(report), "recon": recon.summary() if recon else ""})
        if write:
            if state.killswitch.level == KillLevel.CANCEL_ORDERS and broker.is_connected():
                for o in broker.open_orders():
                    if broker.cancel(o.client_order_id):
                        state.journal.append("order_cancel_requested", coid=o.client_order_id, reason="kill_switch")
            if recon is not None and not recon.clean:
                state.journal.append("recon_break", as_of=d, summary=recon.summary(),
                                     breaks=[list(b) for b in recon.position_breaks])
            state.journal.append("run_halted", as_of=d, reason="preflight")
            state.append_decision({**base, "status": outcome.status})
        _notify(notifier, f"[{cfg.name}] {d} HALTED preflight\n{report}")
        printer(f"PREFLIGHT FAILED\n{report}")
        return outcome

    close = view.field("close").loc[as_of]
    if hasattr(broker, "set_prices"):
        broker.set_prices(close.dropna().to_dict())
    nav = broker.nav() if hasattr(broker, "nav") else broker.cash()

    # ---- event-driven risk rules (SPEC-08 §08.5): breaches latch the kill switch before any decision
    if write and cfg.rules.enabled:
        r = cfg.rules
        events = state.journal.events()
        intents = {e["payload"]["coid"]: e["payload"] for e in events if e["event"] == "order_intent"}
        tca = fill_tca([e["payload"] for e in events if e["event"] == "fill"], intents, view.field("open"), cost_model(cfg))
        eq_now = pd.concat([state.equity_history(), pd.Series({as_of: nav})])
        ctx = RiskContext(equity=eq_now[~eq_now.index.duplicated(keep="last")], journal=events, tca=tca)
        rules = default_rules(r.daily_loss, r.drawdown_flatten, r.reject_streak, r.slippage_z, r.slippage_n, r.dry_run)
        for b in evaluate_rules(rules, ctx):
            state.journal.append("rule_breach", rule=b.rule, action=b.action.name, detail=b.detail, dry_run=b.dry_run)
            if not b.dry_run:
                state.killswitch.trip(b.action, f"{b.rule}: {b.detail}", by="risk_rule")
        if state.killswitch.level not in (KillLevel.CLEAR, KillLevel.FLATTEN):
            lvl = state.killswitch.level
            if lvl >= KillLevel.CANCEL_ORDERS:
                for o in broker.open_orders():
                    if broker.cancel(o.client_order_id):
                        state.journal.append("order_cancel_requested", coid=o.client_order_id, reason="risk_rule")
            state.journal.append("run_halted", as_of=d, reason="risk_rule", level=lvl.name)
            state.append_decision({**base, "status": "halted_risk_rule", "level": lvl.name})
            _notify(notifier, f"[{cfg.name}] {d} HALTED by risk rule: {state.killswitch.status().get('reason')}")
            return RunOutcome("halted_risk_rule", d, {"level": lvl.name, "reason": state.killswitch.status().get("reason")})
    kill = state.killswitch.level
    limits = approved.caps if approved is not None and approved.caps is not None else cfg.limits

    # ---- identical strategy + construction code as the backtest
    scores = compute_scores(view, cfg)
    w_prev = None
    if cfg.construction.no_trade_band > 0:  # the band compares with the previous CONSTRUCTION target (as the backtest)
        raw = [e["payload"]["raw_targets"] for e in state.journal.events("decision_computed")
               if e["payload"].get("raw_targets")]
        w_prev = pd.Series(raw[-1], dtype=float) if raw else None
    targets_all = compute_targets(view, cfg, scores=scores, only_dates=pd.DatetimeIndex([as_of]), w_prev=w_prev)
    row = targets_all.loc[as_of]
    eq_hist = pd.concat([state.equity_history(), pd.Series({as_of: nav})])
    ov = overlay(cfg)
    mult = ov(eq_hist[~eq_hist.index.duplicated(keep="last")]) if ov else 1.0

    if kill == KillLevel.FLATTEN:
        target, status = pd.Series(0.0, index=close.index), "flatten"
    elif row.isna().all():
        target, status = None, "hold"
    else:
        target, status = row.fillna(0.0) * mult, "trade"

    # orders are deltas vs the REACHABLE book: positions + still-working orders (no re-placing after a crash)
    open_orders = broker.open_orders()
    effective = dict(broker.positions())
    for o in open_orders:
        effective[o.symbol] = effective.get(o.symbol, 0) + o.remaining_signed_qty
    orders, checks = [], []
    if target is not None:
        orders = targets_to_orders(target, effective, close, nav, cfg.strategy, d, cfg.version,
                                   min_trade_notional=cfg.execution.min_trade_notional)
        checks = check_orders(orders, broker.positions(), close, nav, limits, kill, open_orders=open_orders,
                              seen_ids=state.submitted_coids())  # a coid is never reused for a new quantity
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

    j = state.journal
    raw_targets = {k: float(v) for k, v in row.dropna().items() if v} if row.notna().any() else None
    j.append("decision_computed", as_of=d, status=status, gross_multiplier=mult, targets=summary["targets"],
             orders=summary["orders"], rejected=rejected, raw_targets=raw_targets)
    submit_error = None
    for o in accepted:
        j.append("order_intent", coid=o.client_order_id, symbol=o.symbol, qty=o.signed_qty, ref_price=o.ref_price, as_of=d)
        try:
            res = checked_submit(broker, o)
        except BrokerRejected as e:  # venue refused: terminal, no side effect, keep going
            j.append("order_rejected", coid=o.client_order_id, reason=str(e))
            continue
        except BrokerContractError as e:  # the venue's answer cannot be trusted: stop and cancel
            j.append("contract_violation", coid=o.client_order_id, error=str(e))
            j.append("order_unknown", coid=o.client_order_id, error=str(e))
            state.killswitch.trip(KillLevel.CANCEL_ORDERS, f"broker contract violation: {e}", by="runner")
            submit_error = repr(e)
            break
        except Exception as e:  # unknown outcome: never retry blindly, resolve via get_order next run
            j.append("order_unknown", coid=o.client_order_id, error=repr(e))
            submit_error = repr(e)
            break
        j.append("order_submitted", coid=o.client_order_id, broker_order_id=res.broker_order_id)

    # confirm the book: journal fills already reflected in the snapshot, then save it atomically
    seen = state.ingested_fill_keys()
    for f in broker.fills():
        if fill_key(f) not in seen:
            _journal_fill(state, f, included_in_snapshot=True)
    try:
        snap = broker.positions()
    except StaleSnapshot as e:  # lost the venue mid-run: keep the old snapshot, next run reconciles
        j.append("run_halted", as_of=d, reason="stale_snapshot", error=str(e))
        state.append_decision({**base, **summary, "status": "submit_error", "error": str(e)})
        return RunOutcome("submit_error", d, {**summary, "error": str(e)})
    state.book.save({"positions": snap, "as_of": d})
    nav_after = broker.nav() if hasattr(broker, "nav") else broker.cash()
    if submit_error:
        j.append("run_halted", as_of=d, reason="submit_error", error=submit_error)
        state.append_decision({**base, **summary, "status": "submit_error", "error": submit_error})
        _notify(notifier, f"[{cfg.name}] {d} SUBMIT ERROR: {submit_error}")
        return RunOutcome("submit_error", d, {**summary, "error": submit_error})
    j.append("run_completed", as_of=d, nav_after=nav_after, n_orders=len(accepted), positions=snap)
    state.append_decision({**base, **summary, "nav_after": nav_after})  # derived view, BEFORE notifying
    _notify(notifier, f"[{cfg.name}] {d} {status}: {len(accepted)} orders, {len(rejected)} rejected, NAV {nav_after:,.0f}")
    return RunOutcome("traded" if accepted else status, d, summary)


def _notify(notifier, msg: str) -> None:
    if notifier is None:
        return
    try:
        notifier(msg)
    except Exception as e:  # a failed alert must never lose the decision (Hands-On ch17)
        print(f"notification failed: {e!r}")
