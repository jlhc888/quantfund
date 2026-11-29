"""In-process fake venues (SPEC-20 §20.8): CI never touches the network.

- ``FakeAlpacaHTTP`` sits at the HTTP layer, so the real ``AlpacaTransport`` request/response code is exercised.
- ``FakeIB`` + ``fake_ib_lib`` mimic the ``ib_async`` surface ``IBTransport`` uses (checked against ib_async 2.1.0).
- ``FakeMoomooCtx`` + ``fake_moomoo_lib`` mimic ``moomoo-api`` 10.12's ``OpenSecTradeContext`` and refuse any call that
  omits ``trd_env`` or ``acc_id`` (the SDK would default to the live environment).

Each fake keeps venue state across disconnects (as a real venue does) and has hooks to fill, expire, correct and fail.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd

from quantfund.execution.broker import Mode

SESSION_PRE_OPEN = datetime(2026, 12, 1, 12, 30, tzinfo=UTC)  # Tue 07:30 New York
SESSION_RTH = datetime(2026, 12, 1, 15, 0, tzinfo=UTC)  # Tue 10:00 New York
SYMBOLS = ("AAA", "BBB", "CCC", "SPY")


# ---------------------------------------------------------------------------------------------------- Alpaca
class FakeAlpacaHTTP:
    def __init__(self, account_number: str = "PA123", currency: str = "USD", cash: float = 100_000.0):
        self.account = {"account_number": account_number, "status": "ACTIVE", "currency": currency,
                        "cash": str(cash), "equity": str(cash), "buying_power": str(2 * cash),
                        "trading_blocked": False, "multiplier": "2", "shorting_enabled": True}
        self.assets = {s: {"id": f"asset-{s}", "symbol": s, "class": "us_equity", "status": "active",
                           "tradable": True, "shortable": True, "borrow_status": "easy_to_borrow"} for s in SYMBOLS}
        self.orders: dict[str, dict] = {}
        self.positions: dict[str, dict] = {}
        self.activities: list[dict] = []
        self.calls: list[tuple[str, str]] = []
        self.fail_next: list[int] = []
        self._ids = itertools.count(1)
        self.cancel_effective = True

    def __call__(self, method: str, path: str, params: dict | None = None, body: dict | None = None):
        self.calls.append((method, path))
        if self.fail_next:
            return self.fail_next.pop(0), {"message": "injected"}
        params = params or {}
        if path == "/v2/account":
            return 200, dict(self.account)
        if path == "/v2/positions":
            return 200, [dict(p) for p in self.positions.values() if int(p["qty"]) != 0]
        if path == "/v2/orders" and method == "GET":
            return 200, sorted(self.orders.values(), key=lambda o: o["submitted_at"], reverse=True)
        if path == "/v2/orders:by_client_order_id":
            o = next((o for o in self.orders.values() if o["client_order_id"] == params["client_order_id"]), None)
            return (200, dict(o)) if o else (404, {"message": "order not found"})
        if path.startswith("/v2/orders/"):
            oid = path.rsplit("/", 1)[1]
            o = self.orders.get(oid)
            if o is None:
                return 404, {"message": "order not found"}
            if method == "DELETE":
                if self.cancel_effective and o["status"] in ("new", "accepted", "partially_filled"):
                    o["status"] = "canceled"
                return 204, None
            return 200, dict(o)
        if path == "/v2/orders" and method == "POST":
            if any(o["client_order_id"] == body["client_order_id"] for o in self.orders.values()):
                return 422, {"message": "client_order_id must be unique"}
            a = self.assets.get(body["symbol"])
            oid = f"ord-{next(self._ids)}"
            o = {"id": oid, "client_order_id": body["client_order_id"], "symbol": body["symbol"],
                 "asset_id": a["id"] if a else "", "side": body["side"], "qty": body["qty"], "filled_qty": "0",
                 "filled_avg_price": None, "type": body["type"], "time_in_force": body["time_in_force"],
                 "limit_price": body.get("limit_price"), "status": "accepted" if body["time_in_force"] == "opg"
                 else "new", "submitted_at": datetime.now(UTC).isoformat(), "updated_at": datetime.now(UTC).isoformat()}
            self.orders[oid] = o
            return 200, dict(o)
        if path == "/v2/account/activities/FILL":
            after = params.get("after")
            rows = [a for a in self.activities if after is None or a["transaction_time"] > after]
            if params.get("page_token"):
                i = next(i for i, a in enumerate(rows) if a["id"] == params["page_token"])
                rows = rows[i + 1:]
            return 200, rows[: int(params.get("page_size", 100))]
        if path.startswith("/v2/assets/"):
            a = self.assets.get(path.rsplit("/", 1)[1])
            return (200, dict(a)) if a else (404, {"message": "asset not found"})
        return 404, {"message": f"no route {method} {path}"}

    # -- hooks
    def fill(self, client_id: str, qty: int, price: float, when: datetime | None = None) -> None:
        o = next(o for o in self.orders.values() if o["client_order_id"] == client_id)
        when = when or datetime.now(UTC)
        prev = int(o["filled_qty"])
        new = prev + qty
        avg = price if not prev else (float(o["filled_avg_price"]) * prev + price * qty) / new
        o.update(filled_qty=str(new), filled_avg_price=str(avg), updated_at=when.isoformat(),
                 status="filled" if new == int(o["qty"]) else "partially_filled")
        sign = 1 if o["side"] == "buy" else -1
        p = self.positions.setdefault(o["asset_id"], {"asset_id": o["asset_id"], "symbol": o["symbol"], "qty": "0"})
        p["qty"] = str(int(p["qty"]) + sign * qty)
        self.activities.append({"id": f"{when:%Y%m%d%H%M%S%f}::{len(self.activities)}", "activity_type": "FILL",
                                "transaction_time": when.isoformat().replace("+00:00", "Z"), "type": "fill",
                                "price": str(price), "qty": str(qty), "side": o["side"], "symbol": o["symbol"],
                                "order_id": o["id"], "cum_qty": str(new), "leaves_qty": str(int(o["qty"]) - new)})

    def expire_open_auction(self) -> None:
        for o in self.orders.values():
            if o["time_in_force"] == "opg" and o["status"] in ("new", "accepted", "partially_filled"):
                o["status"] = "canceled"  # Alpaca cancels unfilled opg orders after the open


# ---------------------------------------------------------------------------------------------------- IB
class _Event:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, h):
        self.handlers.append(h)
        return self

    def emit(self, *a):
        for h in self.handlers:
            h(*a)


@dataclass
class _Stock:
    symbol: str = ""
    exchange: str = "SMART"
    currency: str = "USD"
    conId: int = 0
    secType: str = "STK"
    multiplier: str = ""
    primaryExchange: str = ""


@dataclass
class _Order:
    action: str = "BUY"
    totalQuantity: float = 0
    orderType: str = "MKT"
    lmtPrice: float = 0.0
    tif: str = "DAY"
    orderRef: str = ""
    account: str = ""
    outsideRth: bool = False
    transmit: bool = True
    orderId: int = 0
    permId: int = 0


fake_ib_lib = SimpleNamespace(Stock=_Stock, Order=_Order, IB=None)


class FakeIB:
    def __init__(self, account: str = "DU1234567", base: str = "USD", net_liq: float = 1_000_000.0,
                 usd_rate: float | None = None, extra_cash: dict | None = None):
        self.account, self.errorEvent = account, _Event()
        self.connected, self.refuse = False, False
        self.base, self.net_liq, self.usd_rate, self.extra_cash = base, net_liq, usd_rate, extra_cash or {}
        self.contracts = {s: [SimpleNamespace(contract=_Stock(s, conId=1000 + i, primaryExchange="NYSE"),
                                              minTick=0.01)] for i, s in enumerate(SYMBOLS)}
        self._trades: list = []
        self._fills: list = []
        self._pos: dict[int, tuple] = {}
        self._ids = itertools.count(1)
        self.cancel_effective = True
        self.calls: list[str] = []

    def connect(self, host, port, clientId=1, timeout=4, account=""):
        self.calls.append("connect")
        if self.refuse:
            raise ConnectionError("refused")
        self.connected = True

    def disconnect(self):
        self.connected = False

    def isConnected(self):
        return self.connected

    def reqCurrentTime(self):
        if not self.connected:
            raise ConnectionError("not connected")
        return datetime.now(UTC)

    def sleep(self, s):
        return True

    def managedAccounts(self):
        return [self.account]

    def accountValues(self, account=""):
        v = [SimpleNamespace(account=self.account, tag="NetLiquidation", value=str(self.net_liq), currency=self.base,
                             modelCode=""),
             SimpleNamespace(account=self.account, tag="TotalCashValue", value=str(self.net_liq), currency=self.base,
                             modelCode=""),
             SimpleNamespace(account=self.account, tag="BuyingPower", value=str(2 * self.net_liq), currency=self.base,
                             modelCode=""),
             SimpleNamespace(account=self.account, tag="CashBalance", value=str(self.net_liq), currency=self.base,
                             modelCode="")]
        if self.usd_rate is not None:
            v.append(SimpleNamespace(account=self.account, tag="ExchangeRate", value=str(1 / self.usd_rate),
                                     currency="USD", modelCode=""))
        for c, amt in self.extra_cash.items():
            v.append(SimpleNamespace(account=self.account, tag="CashBalance", value=str(amt), currency=c, modelCode=""))
        return v

    def positions(self, account=""):
        return [SimpleNamespace(account=self.account, contract=c, position=q, avgCost=0.0)
                for c, q in self._pos.values() if q]

    def trades(self):
        return list(self._trades)

    def reqExecutions(self, execFilter=None):
        return list(self._fills)

    def placeOrder(self, contract, order):
        n = next(self._ids)
        order.orderId, order.permId = n, 9000 + n
        t = SimpleNamespace(contract=contract, order=order,
                            orderStatus=SimpleNamespace(status="PreSubmitted", filled=0, remaining=order.totalQuantity,
                                                        avgFillPrice=0.0),
                            fills=[], log=[SimpleNamespace(time=datetime.now(UTC), status="PreSubmitted")])
        self._trades.append(t)
        return t

    def cancelOrder(self, order, manualCancelOrderTime=""):
        t = next(t for t in self._trades if t.order is order)
        if self.cancel_effective and t.orderStatus.status not in ("Filled", "Cancelled"):
            t.orderStatus.status = "Cancelled"
        return t

    def reqContractDetails(self, contract):
        return list(self.contracts.get(contract.symbol, []))

    # -- hooks
    def fill(self, order_ref: str, qty: int, price: float, when: datetime | None = None, exec_id: str | None = None,
             commission: float = 1.0, commission_currency: str = "USD") -> str:
        t = next(t for t in self._trades if t.order.orderRef == order_ref)
        when = when or datetime.now(UTC)
        exec_id = exec_id or f"0000e0d5.{len(self._fills):08x}.01.01"
        prev = t.orderStatus.filled
        t.orderStatus.filled = prev + qty
        t.orderStatus.avgFillPrice = price if not prev else (t.orderStatus.avgFillPrice * prev + price * qty) / (prev + qty)
        t.orderStatus.status = "Filled" if t.orderStatus.filled == t.order.totalQuantity else "Submitted"
        t.log.append(SimpleNamespace(time=when, status=t.orderStatus.status))
        sign = 1 if t.order.action == "BUY" else -1
        c, q = self._pos.get(t.contract.conId, (t.contract, 0))
        self._pos[t.contract.conId] = (c, q + sign * qty)
        ex = SimpleNamespace(execId=exec_id, time=when, acctNumber=self.account, side="BOT" if sign > 0 else "SLD",
                             shares=qty, price=price, permId=t.order.permId, orderId=t.order.orderId,
                             orderRef=order_ref)
        self._fills.append(SimpleNamespace(contract=t.contract, execution=ex,
                                           commissionReport=SimpleNamespace(execId=exec_id, commission=commission,
                                                                            currency=commission_currency), time=when))
        return exec_id

    def correct(self, exec_id: str, price: float) -> str:
        """IB re-sends a corrected execution with the same stem and the last part bumped."""
        old = next(f for f in self._fills if f.execution.execId == exec_id)
        stem, _, rev = exec_id.rpartition(".")
        new_id = f"{stem}.{int(rev, 16) + 1:02x}"
        ex = SimpleNamespace(**{**vars(old.execution), "execId": new_id, "price": price})
        self._fills.append(SimpleNamespace(contract=old.contract, execution=ex, commissionReport=old.commissionReport,
                                           time=old.time))
        return new_id

    def add_position(self, con_id: int, symbol: str, qty: int, sec_type: str = "STK") -> None:
        self._pos[con_id] = (_Stock(symbol, conId=con_id, secType=sec_type), qty)

    def error(self, code: int) -> None:
        self.errorEvent.emit(-1, code, f"error {code}", None)


# ---------------------------------------------------------------------------------------------------- moomoo
class FakeMoomooCtx:
    def __init__(self, acc_id: int = 281756, env: str = "SIMULATE", currency: str = "USD", cash: float = 100_000.0):
        self.acc_id, self.env, self.currency, self.cash = acc_id, env, currency, cash
        self.orders: list[dict] = []
        self.deals: list[dict] = []
        self.positions: dict[str, int] = {}
        self.calls: list[tuple[str, dict]] = []
        self.unlocked = False
        self._ids = itertools.count(1)
        self.cancel_effective = True

    def _check(self, name, kw):
        self.calls.append((name, dict(kw)))
        if "trd_env" not in kw or "acc_id" not in kw:
            raise AssertionError(f"{name} called without trd_env/acc_id: the SDK would default to REAL")
        if kw["trd_env"] != self.env or int(kw["acc_id"]) != self.acc_id:
            return False
        return True

    @staticmethod
    def _df(rows, cols):
        return pd.DataFrame(rows, columns=cols)

    def get_acc_list(self):
        return 0, self._df([{"acc_id": self.acc_id, "trd_env": self.env}], ["acc_id", "trd_env"])

    def unlock_trade(self, password=None, password_md5=None, is_unlock=True):
        self.unlocked = bool(password)
        return (0, "ok") if password else (-1, "no password")

    def accinfo_query(self, **kw):
        if not self._check("accinfo_query", kw):
            return -1, "wrong account"
        return 0, self._df([{"total_assets": self.cash, "cash": self.cash, "us_cash": self.cash,
                             "power": 2 * self.cash, "currency": self.currency}],
                           ["total_assets", "cash", "us_cash", "power", "currency"])

    def position_list_query(self, **kw):
        if not self._check("position_list_query", kw):
            return -1, "wrong account"
        rows = [{"code": c, "qty": abs(q), "position_side": "LONG" if q > 0 else "SHORT", "currency": "USD"}
                for c, q in self.positions.items() if q]
        return 0, self._df(rows, ["code", "qty", "position_side", "currency"])

    COLS = ["code", "trd_side", "order_type", "order_status", "order_id", "qty", "price", "create_time",
            "updated_time", "dealt_qty", "dealt_avg_price", "remark", "time_in_force"]

    def order_list_query(self, **kw):
        if not self._check("order_list_query", kw):
            return -1, "wrong account"
        return 0, self._df([dict(o) for o in self.orders], self.COLS)

    def place_order(self, price, qty, code, trd_side, order_type="NORMAL", **kw):
        if not self._check("place_order", kw):
            return -1, "wrong account"
        now = (datetime.now(UTC) - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S")
        o = {"code": code, "trd_side": trd_side, "order_type": order_type, "order_status": "SUBMITTED",
             "order_id": str(7000 + next(self._ids)), "qty": float(qty), "price": float(price), "create_time": now,
             "updated_time": now, "dealt_qty": 0.0, "dealt_avg_price": 0.0, "remark": kw.get("remark") or "",
             "time_in_force": kw.get("time_in_force", "DAY")}
        self.orders.append(o)
        return 0, self._df([dict(o)], self.COLS)

    def modify_order(self, modify_order_op, order_id, qty, price, **kw):
        if not self._check("modify_order", kw):
            return -1, "wrong account"
        o = next(o for o in self.orders if o["order_id"] == str(order_id))
        if self.cancel_effective and modify_order_op == "CANCEL" and o["order_status"] in ("SUBMITTED", "FILLED_PART"):
            o["order_status"] = "CANCELLED_PART" if o["dealt_qty"] else "CANCELLED_ALL"
        return 0, self._df([{"order_id": order_id}], ["order_id"])

    def deal_list_query(self, **kw):
        if not self._check("deal_list_query", kw):
            return -1, "wrong account"
        if kw["trd_env"] == "SIMULATE":
            return -1, "paper accounts have no deal queries"
        return 0, self._df([dict(d) for d in self.deals], ["code", "deal_id", "order_id", "qty", "price", "trd_side",
                                                            "create_time"])

    def history_deal_list_query(self, **kw):
        return self.deal_list_query(**{k: v for k, v in kw.items() if k not in ("start", "end")})

    def close(self, reason=None):
        return None

    # -- hooks
    def fill(self, remark: str, qty: int, price: float, when: datetime | None = None) -> None:
        o = next(o for o in self.orders if o["remark"] == remark)
        when = (when or datetime.now(UTC)).astimezone(UTC) - timedelta(hours=5)  # New York wall clock (December)
        prev = o["dealt_qty"]
        o["dealt_qty"] = prev + qty
        o["dealt_avg_price"] = price if not prev else (o["dealt_avg_price"] * prev + price * qty) / (prev + qty)
        o["order_status"] = "FILLED_ALL" if o["dealt_qty"] == o["qty"] else "FILLED_PART"
        o["updated_time"] = when.strftime("%Y-%m-%d %H:%M:%S")
        sign = 1 if o["trd_side"] == "BUY" else -1
        self.positions[o["code"]] = self.positions.get(o["code"], 0) + sign * qty
        self.deals.append({"code": o["code"], "deal_id": f"D{len(self.deals) + 1}", "order_id": o["order_id"],
                           "qty": float(qty), "price": price, "trd_side": o["trd_side"],
                           "create_time": o["updated_time"]})


fake_moomoo_lib = SimpleNamespace(RET_OK=0, TrdMarket=SimpleNamespace(US="US"),
                                  SecurityFirm=SimpleNamespace(FUTUMY="FUTUMY", FUTUINC="FUTUINC"),
                                  OpenSecTradeContext=None)


# ---------------------------------------------------------------------------------------------------- builders
@dataclass
class FakeVenue:
    adapter: object
    fake: object
    clock: dict = field(default_factory=dict)  # {"now": datetime}: tests move time by assigning to it


def fake_adapter(venue: str, mode: Mode = Mode.PAPER, now: datetime | None = None, state_dir=None,
                 allow_short: bool = False, open_style: str | None = None, **fake_kw) -> FakeVenue:
    """An adapter wired to a fake venue, with a controllable clock (pre-open for IB/Alpaca, RTH for moomoo)."""
    from quantfund.execution.venues.alpaca import LIVE_URL, PAPER_URL, AlpacaTransport
    from quantfund.execution.venues.base import VenueAdapter
    from quantfund.execution.venues.ib import IBTransport
    from quantfund.execution.venues.moomoo import MoomooTransport

    box = {"now": now or (SESSION_RTH if venue == "moomoo" else SESSION_PRE_OPEN)}
    clock = lambda: box["now"]  # noqa: E731
    if venue == "alpaca":
        fake = FakeAlpacaHTTP(**fake_kw)
        t = AlpacaTransport(fake, PAPER_URL if mode == Mode.PAPER else LIVE_URL, clock=clock, sleep=lambda s: None)
        acct = fake.account["account_number"]
    elif venue == "ib":
        fake_kw.setdefault("account", "DU1234567" if mode == Mode.PAPER else "U7654321")
        fake = FakeIB(**fake_kw)
        t = IBTransport(fake.account, port=4002 if mode == Mode.PAPER else 4001, ib=fake, lib=fake_ib_lib)
        acct = fake.account
    elif venue == "moomoo":
        fake = FakeMoomooCtx(env="SIMULATE" if mode == Mode.PAPER else "REAL", **fake_kw)
        t = MoomooTransport(str(fake.acc_id), mode, ctx=fake, lib=fake_moomoo_lib, sleep=lambda s: None)
        acct = str(fake.acc_id)
    else:
        raise ValueError(venue)
    style = open_style or ("after_open" if venue == "moomoo" else "moo")
    ad = VenueAdapter(t, mode, acct, state_dir, open_style=style, allow_short=allow_short, clock=clock)
    ad.connect()
    return FakeVenue(ad, fake, box)
