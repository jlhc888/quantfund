"""Alpaca Trading API transport (SPEC-20 §20.4), over plain HTTPS: no SDK, so the fake can sit at the HTTP layer and
the real request/response code is what the tests exercise.

Facts from Alpaca's docs (read 2026-11-29): paper `https://paper-api.alpaca.markets`, live `https://api.alpaca.markets`;
headers `APCA-API-KEY-ID` / `APCA-API-SECRET-KEY`; `client_order_id` ≤ 128 chars with a lookup endpoint;
`time_in_force` `opg` (rejected 09:28–19:00 ET) and `cls` (rejected 15:50–19:00 ET); fills are account activities of
type `FILL`.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from datetime import time as dtime

from quantfund.execution.broker import BrokerDisconnected, BrokerRejected, Capability, IdentityMismatch, Mode
from quantfund.execution.orders import Side
from quantfund.execution.venues.base import (
    Instrument,
    OrderSpec,
    VenueAccount,
    VenueFill,
    VenueOrder,
    VenuePosition,
    VenueStateError,
    ny_now,
)

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
STATES = {"new": "SUBMITTED", "accepted": "SUBMITTED", "pending_new": "SUBMITTED", "pending_cancel": "SUBMITTED",
          "partially_filled": "PARTIALLY_FILLED", "filled": "FILLED", "canceled": "CANCELED",
          "expired": "EXPIRED", "done_for_day": "EXPIRED", "rejected": "REJECTED"}
TIF = {"MOO": ("market", "opg"), "MKT": ("market", "day"), "LMT": ("limit", "day"), "MOC": ("market", "cls")}

Http = Callable[[str, str, dict | None, dict | None], tuple[int, object]]


def _ts(v) -> str:
    if not v:
        return ""
    return datetime.fromisoformat(str(v).replace("Z", "+00:00")).astimezone(UTC).isoformat()


def urllib_http(base_url: str, key_id: str, secret: str, timeout: float = 15.0) -> Http:
    def call(method: str, path: str, params: dict | None = None, body: dict | None = None):
        url = base_url + path + (("?" + urllib.parse.urlencode(params)) if params else "")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers={
            "APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret, "Content-Type": "application/json",
            "User-Agent": "quantfund-research/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 — fixed Alpaca host
                raw = r.read()
                return r.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw) if raw else None
            except ValueError:
                return e.code, {"message": raw.decode(errors="replace")[:300]}
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise BrokerDisconnected(f"alpaca: {e}") from None

    return call


class AlpacaTransport:
    venue = "alpaca"

    def __init__(self, http: Http, base_url: str, clock: Callable[[], datetime] = lambda: datetime.now(UTC),
                 sleep: Callable[[float], None] = time.sleep, max_retries: int = 3, cancel_timeout: float = 10.0):
        self.http, self.base_url, self.clock, self.sleep = http, base_url, clock, sleep
        self.max_retries, self.cancel_timeout = max_retries, cancel_timeout
        self._connected = False
        self._acct: dict | None = None

    # ------------------------------------------------------------------------------------------- http
    def _call(self, method: str, path: str, params: dict | None = None, body: dict | None = None,
              ok404: bool = False):
        for attempt in range(self.max_retries + 1):
            status, js = self.http(method, path, params, body)
            if status == 429 or status >= 500:
                if attempt < self.max_retries:
                    self.sleep(min(2 ** attempt, 8))
                    continue
                raise BrokerDisconnected(f"alpaca {method} {path}: HTTP {status} after {attempt + 1} attempts")
            if status == 404 and ok404:
                return None
            if status in (401, 403):
                raise IdentityMismatch(f"alpaca {method} {path}: HTTP {status} {(js or {}).get('message', '')}")
            if status >= 400:
                raise BrokerRejected(f"alpaca {method} {path}: HTTP {status} {(js or {}).get('message', '')}")
            return js
        raise BrokerDisconnected("alpaca: unreachable")  # pragma: no cover

    # ------------------------------------------------------------------------------------------- session
    def connect(self) -> None:
        self._acct = self._call("GET", "/v2/account")
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def environment(self) -> Mode:
        return Mode.PAPER if "paper-api." in self.base_url else Mode.LIVE

    def accounts(self) -> list[str]:
        a = self._acct or self._call("GET", "/v2/account")
        if str(a.get("status", "")).upper() != "ACTIVE" or a.get("trading_blocked"):
            raise IdentityMismatch(f"alpaca account {a.get('account_number')}: status {a.get('status')}, "
                                   f"trading_blocked {a.get('trading_blocked')}")
        return [str(a.get("account_number", ""))]

    def capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.MOO, Capability.MARKET, Capability.LIMIT, Capability.MOC, Capability.SHORT})

    # ------------------------------------------------------------------------------------------- book
    def account(self) -> VenueAccount:
        a = self._call("GET", "/v2/account")
        cur = str(a.get("currency", "USD"))
        return VenueAccount(str(a.get("account_number", "")), cur, float(a["equity"]), float(a["cash"]),
                            float(a["buying_power"]), 1.0 if cur == "USD" else None)

    def positions(self) -> list[VenuePosition]:
        rows = self._call("GET", "/v2/positions") or []
        return [VenuePosition(str(p["asset_id"]), int(float(p["qty"])), "USD", str(p.get("symbol", ""))) for p in rows]

    def _order(self, o: dict) -> VenueOrder:
        status = str(o.get("status", ""))
        if status not in STATES:
            raise VenueStateError(f"alpaca order {o.get('client_order_id')}: status {status!r} is not mapped: halt")
        sign = 1 if o.get("side") == "buy" else -1
        qty, filled = int(float(o.get("qty") or 0)), int(float(o.get("filled_qty") or 0))
        state = STATES[status]
        if state == "SUBMITTED" and filled:
            state = "PARTIALLY_FILLED"
        kind = {("market", "opg"): "MOO", ("market", "cls"): "MOC", ("limit", "day"): "LMT"}.get(
            (o.get("type"), o.get("time_in_force")), "MKT")
        return VenueOrder(str(o.get("client_order_id", "")), str(o["id"]), str(o.get("asset_id", "")), sign * qty,
                          state, sign * filled, float(o["filled_avg_price"]) if o.get("filled_avg_price") else None,
                          kind, "OPG" if o.get("time_in_force") == "opg" else str(o.get("time_in_force", "")).upper(),
                          float(o["limit_price"]) if o.get("limit_price") else None, _ts(o.get("submitted_at")),
                          _ts(o.get("updated_at")), status)

    def orders(self) -> list[VenueOrder]:
        start = ny_now(self.clock()).replace(hour=0, minute=0, second=0, microsecond=0) \
            .astimezone(UTC).isoformat()
        rows = self._call("GET", "/v2/orders", {"status": "all", "after": start, "limit": 500,
                                                "direction": "desc"}) or []
        return [self._order(o) for o in rows]

    def find_order(self, client_id: str) -> VenueOrder | None:
        o = self._call("GET", "/v2/orders:by_client_order_id", {"client_order_id": client_id}, ok404=True)
        return self._order(o) if o else None

    def _auction_cutoff(self, kind: str) -> None:
        """AC-20.4.2: refuse locally what Alpaca would reject (opg 09:28–19:00 ET, cls 15:50–19:00 ET)."""
        t = ny_now(self.clock()).time()
        if kind == "MOO" and dtime(9, 28) <= t < dtime(19, 0):
            raise BrokerRejected(f"alpaca: market-on-open orders are refused between 09:28 and 19:00 ET (now {t:%H:%M})")
        if kind == "MOC" and dtime(15, 50) <= t < dtime(19, 0):
            raise BrokerRejected(f"alpaca: market-on-close orders are refused between 15:50 and 19:00 ET (now {t:%H:%M})")

    def place(self, spec: OrderSpec) -> VenueOrder:
        self._auction_cutoff(spec.kind)
        typ, tif = TIF[spec.kind]
        body = {"symbol": spec.instrument.code or spec.instrument.symbol, "qty": str(int(spec.qty)),
                "side": "buy" if spec.side == Side.BUY else "sell", "type": typ, "time_in_force": tif,
                "client_order_id": spec.client_id, "extended_hours": False}
        if spec.kind == "LMT":
            body["limit_price"] = f"{spec.limit_price:.2f}" if spec.limit_price >= 1 else f"{spec.limit_price:.4f}"
        return self._order(self._call("POST", "/v2/orders", body=body))

    def cancel(self, order: VenueOrder) -> bool:
        self._call("DELETE", f"/v2/orders/{order.venue_order_id}", ok404=True)
        for _ in range(max(1, int(self.cancel_timeout / 0.5))):  # confirmed or not, never an endless wait
            o = self._call("GET", f"/v2/orders/{order.venue_order_id}", ok404=True)
            if o and o.get("status") == "canceled":
                return True
            if not o or o.get("status") in ("filled", "expired", "rejected", "done_for_day"):
                return False
            self.sleep(0.5)
        return False

    def fills(self, since: str | None = None) -> list[VenueFill]:
        """Account activities of type FILL (paged); fills while disconnected are found here (AC-20.1.8)."""
        params: dict = {"page_size": 100, "direction": "asc"}
        if since:
            params["after"] = since
        else:
            params["after"] = ny_now(self.clock()).replace(hour=0, minute=0, second=0, microsecond=0) \
                .astimezone(UTC).isoformat()
        out, seen = [], 0
        orders: dict[str, tuple[str, str]] = {}  # order id -> (client_order_id, asset_id)
        while True:
            rows = self._call("GET", "/v2/account/activities/FILL", params) or []
            for a in rows:
                oid = str(a.get("order_id", ""))
                if oid not in orders:
                    o = self._call("GET", f"/v2/orders/{oid}", ok404=True) or {}
                    orders[oid] = (str(o.get("client_order_id", "")), str(o.get("asset_id", a.get("symbol", ""))))
                sign = 1 if a.get("side") == "buy" else -1
                out.append(VenueFill(str(a["id"]), 0, oid, orders[oid][1], sign * int(float(a["qty"])),
                                     float(a["price"]), _ts(a["transaction_time"]), orders[oid][0]))
            seen += 1
            if len(rows) < params["page_size"] or seen > 200:
                break
            params["page_token"] = rows[-1]["id"]
        return out

    def resolve(self, symbol: str) -> list[Instrument]:
        a = self._call("GET", f"/v2/assets/{urllib.parse.quote(symbol)}", ok404=True)
        if not a or not a.get("tradable") or a.get("status") != "active" or a.get("class") != "us_equity":
            return []
        borrow = a.get("borrow_status") or ("easy_to_borrow" if a.get("easy_to_borrow") else None)
        return [Instrument(str(a["id"]), symbol, "STK", "USD", 1.0, None,
                           bool(a.get("shortable")) and borrow == "easy_to_borrow", str(a.get("symbol", symbol)))]

