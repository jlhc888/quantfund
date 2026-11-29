"""System status (SPEC-21 §21.3): data providers, news and brokers.

Passive status reads only files (store metadata, ``.env`` variable *names*, status files) and is what the dashboard
shows. Active checks (``status-check``) make one cheap request per configured provider and connect to each configured
broker, writing ``state/system_status.json``. Secrets never appear: only whether a variable is set, and every error
text is redacted with the notifier's rules.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from quantfund.core.notify import redact, secrets_from
from quantfund.core.persist import atomic_write_text

STATUS_FILE = "system_status.json"
VENUE_STATUS = "venue_status.json"


@dataclass(frozen=True)
class Provider:
    name: str
    key: str
    env: tuple[str, ...]  # variables it needs (empty: free)
    sources: tuple[str, ...]  # store meta "source" values it produces
    purpose: str
    optional_env: bool = False  # works without the variable, better with it


PROVIDERS = (
    Provider("Yahoo Finance", "yahoo", (), ("market:yahoo", "yfinance"), "market desk prices, news, option chains"),
    Provider("FMP", "fmp", ("QF_FMP_KEY",), ("fmp",), "prices incl. delisted, fundamentals, insiders, Congress"),
    Provider("Equibles", "equibles", ("QF_EQUIBLES_KEY",), ("equibles",),
             "prices, facts, insiders, Congress, short interest, 13D/G"),
    Provider("SEC EDGAR", "sec", ("QF_SEC_USER_AGENT",), ("sec",), "XBRL fundamentals, Form 4, 13F"),
    Provider("House Clerk", "house_clerk", (), ("house_clerk",), "Congressional trade disclosures"),
    Provider("OpenFIGI", "openfigi", ("QF_OPENFIGI_KEY",), ("openfigi",), "CUSIP → ticker mapping", True),
    Provider("Finviz Elite", "finviz", ("QF_FINVIZ_TOKEN",), ("market:finviz",), "screens (Elite export)"),
)


def env_names(root: str | Path = ".", env: Mapping[str, str] | None = None) -> set[str]:
    """Names of variables that are set, from the process and the project's .env (values are never kept)."""
    from quantfund.ops.jobs import load_dotenv

    names = {k for k, v in (os.environ if env is None else env).items() if v}
    names |= {k for k, v in load_dotenv(Path(root) / ".env").items() if v}
    return names


def store_freshness(store_root: str | Path) -> dict[str, dict]:
    """Latest version's metadata of every dataset, keyed by dataset (read-only)."""
    out = {}
    root = Path(store_root)
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        vs = sorted((int(p.name[2:]), p) for p in d.glob("v=*") if p.name[2:].isdigit())
        if not vs:
            continue
        try:
            meta = json.loads((vs[-1][1] / "meta.json").read_text())
        except (OSError, ValueError):
            continue
        out[d.name] = meta
    return out


def _age_hours(ts: str | None, now: datetime) -> float | None:
    if not ts:
        return None
    try:
        t = datetime.fromisoformat(str(ts))
    except ValueError:
        return None
    t = t if t.tzinfo else t.replace(tzinfo=UTC)
    return round((now - t).total_seconds() / 3600, 1)


def provider_rows(store_root: str | Path = "data_store", root: str | Path = ".", env: Mapping[str, str] | None = None,
                  now: datetime | None = None, stale_hours: float = 36.0) -> list[dict]:
    """AC-21.3.1: configured (never the value), newest successful fetch, freshness, datasets."""
    now = now or datetime.now(UTC)
    names = env_names(root, env)
    fresh = store_freshness(store_root)
    rows = []
    for p in PROVIDERS:
        configured = all(e in names for e in p.env) if p.env else True
        hits = {ds: m for ds, m in fresh.items() if str(m.get("source", "")) in p.sources}
        last = max((m.get("fetched_at") or m.get("created_at") for m in hits.values()), default=None)
        age = _age_hours(last, now)
        if not configured and not p.optional_env:
            state = "not configured"
        elif last is None:
            state = "never fetched"
        elif age is not None and age > stale_hours:
            state = "stale"
        else:
            state = "ok"
        errors = sorted({e for m in hits.values() for e in (m.get("errors") or [])})[:5]
        rows.append({"provider": p.name, "key": p.key, "purpose": p.purpose, "configured": configured,
                     "needs": ", ".join(p.env) or "nothing (free)", "last_success": last, "age_hours": age,
                     "state": state, "datasets": sorted(hits), "recent_errors": errors})
    return rows


def broker_rows(configs: Mapping[str, Path], now: datetime | None = None) -> list[dict]:
    """Every broker named in a config, with the last connection check written by venue-check or status-check."""
    from quantfund.core.config import FundConfig

    now = now or datetime.now(UTC)
    rows, seen = [], set()
    for name, path in configs.items():
        cfg = FundConfig.load(path)
        v = cfg.execution.venue
        key = (cfg.state_dir, v.broker if v else "paper")
        if key in seen:
            continue
        seen.add(key)
        st = {}
        p = Path(cfg.state_dir) / VENUE_STATUS
        if p.exists():
            try:
                st = json.loads(p.read_text())
            except ValueError:
                st = {"ok": False, "detail": "unreadable status file"}
        if not v:
            acct = ""
        elif v.account:
            acct = v.account[:2] + "…" + v.account[-3:] if len(v.account) > 6 else v.account
        else:
            acct = f"from QF_{v.broker.upper()}_ACCOUNT"
        rows.append({"config": name, "broker": v.broker if v else "paper (built-in)", "mode": v.mode if v else "paper",
                     "account": acct,
                     "state_dir": cfg.state_dir, "last_check": st.get("checked_at"),
                     "age_hours": _age_hours(st.get("checked_at"), now),
                     "state": ("ok" if st.get("ok") else "failing") if st else ("built-in" if not v else "never checked"),
                     "detail": st.get("detail", "")})
    return rows


def write_venue_status(state_dir: str | Path, ok: bool, detail: str, env: Mapping[str, str] | None = None) -> None:
    secrets = secrets_from(os.environ if env is None else env)
    p = Path(state_dir) / VENUE_STATUS
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, json.dumps({"checked_at": datetime.now(UTC).isoformat(), "ok": bool(ok),
                                     "detail": redact(str(detail), secrets)[:500]}, indent=2))


def run_checks(probes: Mapping[str, Callable[[], str]], out: str | Path, env: Mapping[str, str] | None = None,
               clock: Callable[[], float] = time.monotonic) -> dict:
    """AC-21.3.2: run every probe; a failure is recorded (redacted) and the rest still run."""
    secrets = secrets_from(os.environ if env is None else env)
    results = []
    for name, fn in probes.items():
        t0 = clock()
        try:
            detail, ok = str(fn() or "ok"), True
        except Exception as e:  # noqa: BLE001 — a failing probe is a result, not a crash
            detail, ok = f"{type(e).__name__}: {e}", False
        results.append({"name": name, "ok": ok, "latency_ms": round((clock() - t0) * 1000, 1),
                        "detail": redact(detail, secrets)[:300]})
    doc = {"checked_at": datetime.now(UTC).isoformat(), "results": results}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, json.dumps(doc, indent=2))
    return doc


def read_checks(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"checked_at": None, "results": []}
    try:
        return json.loads(p.read_text())
    except ValueError:
        return {"checked_at": None, "results": [], "error": "unreadable"}


def default_probes(root: str | Path, configs: Mapping[str, Path], env: Mapping[str, str]) -> dict[str, Callable]:
    """One cheap request per configured provider, and a connection check per configured broker."""
    probes: dict[str, Callable] = {}

    def yahoo():
        import yfinance as yf

        h = yf.Ticker("SPY").history(period="5d")
        if h.empty:
            raise RuntimeError("no rows for SPY")
        return f"SPY last close {float(h['Close'].iloc[-1]):.2f}"

    probes["Yahoo Finance"] = yahoo
    if env.get("QF_FMP_KEY"):
        def fmp():
            from quantfund.data.providers import fmp as F

            rows = F.client().get("quote", {"symbol": "SPY"})
            return f"quote rows {len(rows or [])}"

        probes["FMP"] = fmp
    if env.get("QF_EQUIBLES_KEY"):
        def equibles():
            from quantfund.data.providers import equibles as E

            E.client().get("stocks/SPY")
            return "stocks/SPY ok (1 request)"

        probes["Equibles"] = equibles
    if env.get("QF_SEC_USER_AGENT"):
        def sec():
            import urllib.request

            req = urllib.request.Request("https://data.sec.gov/submissions/CIK0000320193.json",
                                         headers={"User-Agent": env["QF_SEC_USER_AGENT"]})
            with urllib.request.urlopen(req, timeout=15) as r:  # noqa: S310 — fixed SEC host
                return f"HTTP {r.status}"

        probes["SEC EDGAR"] = sec
    from quantfund.core.config import FundConfig

    seen = set()
    for name, path in configs.items():
        cfg = FundConfig.load(path)
        if cfg.execution.venue is None or cfg.state_dir in seen:
            continue
        seen.add(cfg.state_dir)

        def broker(cfg=cfg):
            from quantfund.execution.venues.factory import make_broker

            b = make_broker(cfg, env)
            try:
                b.connect()
                a = b.account()
                detail = f"{b.venue} {b.mode.value} connected · NAV {a.nav:,.0f} USD"
                write_venue_status(cfg.state_dir, True, detail, env)
                return detail
            except Exception as e:
                write_venue_status(cfg.state_dir, False, f"{type(e).__name__}: {e}", env)
                raise
            finally:
                try:
                    b.disconnect()
                except Exception:  # noqa: BLE001
                    pass

        probes[f"Broker {cfg.execution.venue.broker} ({name})"] = broker
    return probes
