"""moomoo transport (SPEC-20 §20.5) over moomoo's Python SDK (``moomoo-api``) and its OpenD gateway.

Names were checked against ``moomoo-api`` 10.12: ``OpenSecTradeContext(filter_trdmarket, host, port, is_encrypt,
security_firm)``; every trading call takes ``trd_env`` and ``acc_id`` and **defaults to ``trd_env='REAL'``**, so this
transport passes both on every call and refuses to start without them (AC-20.5.1). Calls return ``(ret, data)`` with
``ret == RET_OK`` (0) and ``data`` a DataFrame; columns used: ``get_acc_list`` acc_id/trd_env, ``accinfo_query``
total_assets/cash/power/currency, ``position_list_query`` code/qty/position_side/currency, ``order_list_query``
code/trd_side/order_type/order_status/order_id/qty/price/create_time/updated_time/dealt_qty/dealt_avg_price/remark/
time_in_force, ``deal_list_query`` code/deal_id/order_id/qty/price/trd_side/create_time.

moomoo documents no US auction orders, so MOO and MOC are not offered; a market order placed outside regular hours is
the adapter's ``open_style`` decision (§20.5.3). Paper (``SIMULATE``) has no fill queries, so paper fills are derived
from closed orders' ``dealt_qty`` / ``dealt_avg_price`` and marked ``derived`` (AC-20.5.2). Deal rows carry no
commission: fills report 0 commission and reconciliation compares cash.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from datetime import UTC, datetime

from quantfund.execution.broker import BrokerDisconnected, BrokerRejected, Capability, IdentityMismatch, Mode
from quantfund.execution.orders import Side
from quantfund.execution.venues.base import (
    NY,
    Instrument,
    OrderSpec,
    RateLimiter,
    VenueAccount,
    VenueFill,
    VenueOrder,
    VenuePosition,
    VenueStateError,
)

OPEN = ("UNSUBMITTED", "WAITING_SUBMIT", "SUBMITTING", "SUBMITTED", "CANCELLING_PART", "CANCELLING_ALL")
STATES = {**{s: "SUBMITTED" for s in OPEN}, "FILLED_PART": "PARTIALLY_FILLED", "FILLED_ALL": "FILLED",
          "CANCELLED_PART": "CANCELED", "CANCELLED_ALL": "CANCELED", "FILL_CANCELLED": "CANCELED",
          "DELETED": "CANCELED", "FAILED": "REJECTED", "SUBMIT_FAILED": "REJECTED", "DISABLED": "REJECTED"}


def _enum(v) -> str:
    """SDK enums are plain strings ('REAL', 'MARKET'); tolerate objects with a name too."""
    return str(getattr(v, "name", v)).split(".")[-1]


def _ts(s) -> str:
    """moomoo reports US-market times as New York wall-clock strings (verify in qualification)."""
    if not s:
        return ""
    t = datetime.fromisoformat(str(s).replace(" ", "T"))
    return (t.replace(tzinfo=NY) if t.tzinfo is None else t).astimezone(UTC).isoformat()


class MoomooTransport:
    venue = "moomoo"

    def __init__(self, account_id: str, mode: Mode | str, host: str = "127.0.0.1", port: int = 11111,
                 security_firm: str = "FUTUMY", ctx=None, lib=None, trade_password_env: str = "QF_MOOMOO_TRADE_PWD",
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 cancel_timeout: float = 10.0):
        if not account_id or not str(account_id).isdigit():
            raise IdentityMismatch("moomoo: acc_id must be the numeric account id (refusing to default)")
        mode = Mode(mode)
        if mode not in (Mode.PAPER, Mode.LIVE):
            raise IdentityMismatch(f"moomoo: mode {mode.value} has no trading environment")
        if lib is None:
            import moomoo as lib  # noqa: PLC0415 — optional dependency group `moomoo`
        self.lib = lib
        self.acc_id = int(account_id)
        self.trd_env = "SIMULATE" if mode == Mode.PAPER else "REAL"  # never left to the SDK's REAL default
        self.mode, self.host, self.port, self.security_firm = mode, host, port, security_firm
        self.ctx, self._ctx_given = ctx, ctx is not None
        self.trade_password_env, self.sleep, self.cancel_timeout = trade_password_env, sleep, cancel_timeout
        self.place_limiter = RateLimiter(14, 30.0, 0.05, clock, sleep)  # docs: 15 / 30 s per account, >= 0.02 s apart
        self.query_limiter = RateLimiter(9, 30.0, 0.0, clock, sleep)  # docs: 10 / 30 s with refresh_cache=True
        self._connected = False
        self._unlocked = False

    # ------------------------------------------------------------------------------------------- calls
    def _call(self, name: str, limiter: RateLimiter | None = None, **kw):
        """Every account-scoped call goes through here, with trd_env and acc_id always explicit."""
        if not self._connected or self.ctx is None:
            raise BrokerDisconnected("moomoo: not connected to OpenD")
        kw = {"trd_env": self.trd_env, "acc_id": self.acc_id, **kw}
        if kw["trd_env"] not in ("SIMULATE", "REAL") or kw["acc_id"] != self.acc_id:  # AC-20.5.1
            raise IdentityMismatch(f"moomoo {name}: trading environment or account not explicit")
        if limiter is not None:
            limiter.wait()
        try:
            ret, data = getattr(self.ctx, name)(**kw)
        except (ConnectionError, OSError) as e:
            raise BrokerDisconnected(f"moomoo {name}: {e}") from None
        if ret != getattr(self.lib, "RET_OK", 0):
            raise BrokerRejected(f"moomoo {name}: {data}")
        return data

    # ------------------------------------------------------------------------------------------- session
    def connect(self) -> None:
        if not self._ctx_given:
            self.ctx = self.lib.OpenSecTradeContext(filter_trdmarket=self.lib.TrdMarket.US, host=self.host,
                                                    port=self.port,
                                                    security_firm=getattr(self.lib.SecurityFirm, self.security_firm))
        self._connected = True
        if self.trd_env == "REAL" and not self._unlocked and os.environ.get(self.trade_password_env):
            ret, data = self.ctx.unlock_trade(password=os.environ[self.trade_password_env], is_unlock=True)
            if ret != getattr(self.lib, "RET_OK", 0):
                raise IdentityMismatch(f"moomoo: unlock_trade failed: {data}")
            self._unlocked = True

    def disconnect(self) -> None:
        self._connected = False
        if self.ctx is not None and not self._ctx_given:
            self.ctx.close()
            self.ctx = None

    def is_connected(self) -> bool:
        return self._connected

    def environment(self) -> Mode:
        return self.mode

    def accounts(self) -> list[str]:
        if not self._connected:
            raise BrokerDisconnected("moomoo: not connected")
        ret, df = self.ctx.get_acc_list()
        if ret != getattr(self.lib, "RET_OK", 0):
            raise BrokerRejected(f"moomoo get_acc_list: {df}")
        return [str(r["acc_id"]) for _, r in df.iterrows() if _enum(r["trd_env"]) == self.trd_env]

    def capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.MARKET, Capability.LIMIT, Capability.SHORT})  # no US MOO/MOC

    # ------------------------------------------------------------------------------------------- book
    def account(self) -> VenueAccount:
        df = self._call("accinfo_query", self.query_limiter, refresh_cache=True, currency="USD")
        r = df.iloc[0]
        cur = _enum(r.get("currency", "USD")) or "USD"
        cash = float(r["us_cash"]) if "us_cash" in r and r["us_cash"] == r["us_cash"] else float(r.get("cash", 0.0))
        return VenueAccount(str(self.acc_id), cur, float(r["total_assets"]), cash, float(r["power"]),
                            1.0 if cur == "USD" else None)

    def positions(self) -> list[VenuePosition]:
        df = self._call("position_list_query", self.query_limiter, refresh_cache=True)
        out = []
        for _, r in df.iterrows():
            q = int(float(r["qty"]))
            if _enum(r.get("position_side", "LONG")) == "SHORT":
                q = -abs(q)
            code = str(r["code"])
            out.append(VenuePosition(code, q, _enum(r.get("currency", "USD")) or "USD", code.split(".", 1)[-1]))
        return [p for p in out if p.qty != 0]

    def _order(self, r) -> VenueOrder:
        st = _enum(r["order_status"])
        if st not in STATES:
            raise VenueStateError(f"moomoo order {r.get('remark')}: status {st!r} is not mapped: halt")
        sign = 1 if _enum(r["trd_side"]) in ("BUY", "BUY_BACK") else -1
        filled = int(float(r.get("dealt_qty") or 0))
        state = STATES[st]
        if state == "SUBMITTED" and filled:
            state = "PARTIALLY_FILLED"
        kind = "LMT" if _enum(r["order_type"]) == "NORMAL" else "MKT"
        avg = float(r["dealt_avg_price"]) if filled else None
        return VenueOrder(str(r.get("remark") or ""), str(r["order_id"]), str(r["code"]), sign * int(float(r["qty"])),
                          state, sign * filled, avg, kind, _enum(r.get("time_in_force", "DAY")),
                          float(r["price"]) if kind == "LMT" else None, _ts(r.get("create_time")),
                          _ts(r.get("updated_time")), st)

    def orders(self) -> list[VenueOrder]:
        df = self._call("order_list_query", self.query_limiter, refresh_cache=True)
        return [self._order(r) for _, r in df.iterrows()]

    def find_order(self, client_id: str) -> VenueOrder | None:
        hits = [o for o in self.orders() if o.client_id == client_id]
        return hits[-1] if hits else None

    def place(self, spec: OrderSpec) -> VenueOrder:
        if spec.kind not in ("MKT", "LMT"):
            raise BrokerRejected(f"moomoo: {spec.kind} orders are not available for US stocks")
        price = spec.limit_price if spec.kind == "LMT" else (spec.ref_price or 0.0)  # SDK needs a price for MARKET
        df = self._call("place_order", self.place_limiter, price=float(price), qty=float(spec.qty),
                        code=spec.instrument.code or f"US.{spec.instrument.symbol}",
                        trd_side="BUY" if spec.side == Side.BUY else "SELL",
                        order_type="NORMAL" if spec.kind == "LMT" else "MARKET", remark=spec.client_id,
                        time_in_force="DAY", session="RTH")
        return self._order(df.iloc[0])

    def cancel(self, order: VenueOrder) -> bool:
        self._call("modify_order", self.place_limiter, modify_order_op="CANCEL", order_id=order.venue_order_id,
                   qty=0, price=0)
        for _ in range(max(1, int(self.cancel_timeout / 0.5))):
            now = self.find_order(order.client_id)
            if now is not None and now.state == "CANCELED":
                return True
            if now is None or now.state in ("FILLED", "REJECTED"):
                return False
            self.sleep(0.5)
        return False

    def fills(self, since: str | None = None) -> list[VenueFill]:
        if self.trd_env == "SIMULATE":  # no fill queries on paper: one derived fill per closed order (AC-20.5.2)
            out = []
            for o in self.orders():
                if o.filled_qty and o.state in ("FILLED", "CANCELED"):
                    out.append(VenueFill(f"order:{o.venue_order_id}", 0, o.venue_order_id, o.venue_id, o.filled_qty,
                                         float(o.avg_price or 0.0), o.updated or o.submitted_at, o.client_id,
                                         derived=True))
            return [f for f in out if since is None or f.time > since]
        df = self._call("deal_list_query", self.query_limiter, refresh_cache=True)
        rows = list(df.iterrows())
        if since:
            start = datetime.fromisoformat(since).astimezone(NY).strftime("%Y-%m-%d %H:%M:%S")
            hist = self._call("history_deal_list_query", self.query_limiter, start=start, end="")
            rows += list(hist.iterrows())
        clients = {o.venue_order_id: o.client_id for o in self.orders()}
        out, seen = [], set()
        for _, r in rows:
            did = str(r["deal_id"])
            if did in seen:
                continue
            seen.add(did)
            sign = 1 if _enum(r["trd_side"]) in ("BUY", "BUY_BACK") else -1
            out.append(VenueFill(did, 0, str(r["order_id"]), str(r["code"]), sign * int(float(r["qty"])),
                                 float(r["price"]), _ts(r["create_time"]), clients.get(str(r["order_id"]), "")))
        return [f for f in out if since is None or f.time > since]

    def resolve(self, symbol: str) -> list[Instrument]:
        """The trade context cannot look instruments up; US codes are ``US.<SYMBOL>`` (verify in qualification).
        Borrow availability is unknown, so shorts stay refused on moomoo until it is verified."""
        if not symbol or not symbol.replace(".", "").replace("-", "").isalnum():
            return []
        code = f"US.{symbol}"
        return [Instrument(code, symbol, "STK", "USD", 1.0, None, None, code)]
