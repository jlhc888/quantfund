"""Interactive Brokers transport (SPEC-20 §20.3) over ``ib_async`` (the maintained successor of ``ib_insync``).

Names used here were checked against ``ib_async`` 2.1.0: ``IB.connect/disconnect/isConnected/managedAccounts/
accountValues/positions/trades/reqExecutions/placeOrder/cancelOrder/reqContractDetails/reqCurrentTime/sleep``,
``errorEvent``; ``Order(action,totalQuantity,orderType,lmtPrice,tif,orderRef,account,outsideRth,transmit)``;
``Execution(execId,side,shares,price,time,orderRef,permId,acctNumber)``; ``CommissionReport(execId,commission,
currency)``; ``OrderStatus.status`` values ``PendingSubmit/PreSubmitted/Submitted/ApiPending/PendingCancel/Filled/
Cancelled/ApiCancelled/Inactive/ValidationError``. The library is imported lazily (optional group ``ib``); tests pass a
fake ``ib`` object and a fake ``lib`` module with the same surface.
"""

from __future__ import annotations

from datetime import UTC, datetime

from quantfund.execution.broker import BrokerDisconnected, Capability, IdentityMismatch, Mode
from quantfund.execution.orders import Side
from quantfund.execution.venues.base import (
    Instrument,
    OrderSpec,
    VenueAccount,
    VenueFill,
    VenueOrder,
    VenuePosition,
    VenueStateError,
)

PAPER_PORTS, LIVE_PORTS = (4002, 7497), (4001, 7496)
OPEN = ("PendingSubmit", "PreSubmitted", "Submitted", "ApiPending", "PendingCancel", "ApiUpdate")
STATES = {**{s: "SUBMITTED" for s in OPEN}, "Filled": "FILLED", "Cancelled": "CANCELED", "ApiCancelled": "CANCELED",
          "Inactive": "REJECTED", "ValidationError": "REJECTED"}
LOST, RESTORED = {1100}, {1101, 1102}


def _iso(t) -> str:
    if isinstance(t, datetime):
        return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC).isoformat()
    return str(t or "")


class IBTransport:
    venue = "ib"

    def __init__(self, account_id: str, host: str = "127.0.0.1", port: int = 4002, client_id: int = 11,
                 timeout: float = 10.0, ib=None, lib=None, cancel_timeout: float = 10.0):
        if lib is None:
            import ib_async as lib  # noqa: PLC0415 — optional dependency group `ib`
        self.lib = lib
        self.ib = ib if ib is not None else lib.IB()
        self.account_id, self.host, self.port, self.client_id, self.timeout = account_id, host, port, client_id, timeout
        self.cancel_timeout = cancel_timeout
        self.lost = False
        self.needs_resync = False
        self.events: list[tuple[int, str]] = []
        self.ib.errorEvent += self._on_error

    def _on_error(self, req_id, code, message, *rest) -> None:
        self.events.append((int(code), str(message)))
        if int(code) in LOST:
            self.lost = True
        elif int(code) in RESTORED:
            self.lost = False
            self.needs_resync = True  # AC-20.3.2: a full resync before any submit is accepted

    # ------------------------------------------------------------------------------------------- session
    def connect(self) -> None:
        try:
            self.ib.connect(self.host, self.port, clientId=self.client_id, timeout=self.timeout,
                            account=self.account_id)
        except (ConnectionError, OSError, TimeoutError) as e:
            raise BrokerDisconnected(f"ib: cannot connect to {self.host}:{self.port}: {e}") from None
        self.lost, self.needs_resync = False, False
        self.heartbeat()

    def heartbeat(self) -> None:
        try:
            self.ib.reqCurrentTime()
        except Exception as e:  # noqa: BLE001
            self.lost = True
            raise BrokerDisconnected(f"ib: heartbeat failed: {e}") from None

    def disconnect(self) -> None:
        self.ib.disconnect()

    def is_connected(self) -> bool:
        return bool(self.ib.isConnected()) and not self.lost

    def environment(self) -> Mode:
        """Port and account id must agree (IB paper accounts start with D; to be confirmed in qualification)."""
        by_port = Mode.PAPER if self.port in PAPER_PORTS else Mode.LIVE if self.port in LIVE_PORTS else None
        by_acct = Mode.PAPER if self.account_id.upper().startswith("D") else Mode.LIVE
        if by_port is None:
            raise IdentityMismatch(f"ib: port {self.port} is neither a paper {PAPER_PORTS} nor a live {LIVE_PORTS} port")
        if by_port != by_acct:
            raise IdentityMismatch(f"ib: port {self.port} is {by_port.value} but account {self.account_id} looks "
                                   f"{by_acct.value}")
        return by_port

    def accounts(self) -> list[str]:
        return list(self.ib.managedAccounts())

    def capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.MOO, Capability.MARKET, Capability.LIMIT, Capability.MOC, Capability.SHORT})

    def _alive(self) -> None:
        if not self.is_connected():
            raise BrokerDisconnected("ib: connection lost (1100) or closed")

    # ------------------------------------------------------------------------------------------- book
    def account(self) -> VenueAccount:
        self._alive()
        vals = [v for v in self.ib.accountValues(self.account_id) if not getattr(v, "modelCode", "")]
        get = {(v.tag, v.currency): v.value for v in vals}
        base = next((v.currency for v in vals if v.tag == "NetLiquidation" and v.currency not in ("", "BASE")), "USD")
        rate = None
        if base == "USD":
            rate = 1.0
        elif (x := get.get(("ExchangeRate", "USD"))) not in (None, ""):
            per_usd = float(x)  # units of base per 1 USD
            rate = 1.0 / per_usd if per_usd > 0 else None
        cash = {v.currency: float(v.value) for v in vals if v.tag == "CashBalance" and v.currency not in ("BASE", "")}
        return VenueAccount(self.account_id, base, float(get.get(("NetLiquidation", base), 0.0)),
                            float(get.get(("TotalCashValue", base), 0.0)), float(get.get(("BuyingPower", base), 0.0)),
                            rate, cash)

    def positions(self) -> list[VenuePosition]:
        self._alive()
        return [VenuePosition(str(p.contract.conId), int(p.position), p.contract.currency or "USD", p.contract.symbol)
                for p in self.ib.positions(self.account_id) if int(p.position) != 0]

    def _order(self, t) -> VenueOrder:
        st = t.orderStatus.status
        if st not in STATES:
            raise VenueStateError(f"ib order {t.order.orderRef}: status {st!r} is not mapped: halt")
        sign = 1 if t.order.action == "BUY" else -1
        filled = int(t.orderStatus.filled or 0)
        state = STATES[st]
        if state == "SUBMITTED" and filled:
            state = "PARTIALLY_FILLED"
        kind = {"MOC": "MOC", "LMT": "LMT"}.get(t.order.orderType, "MOO" if t.order.tif == "OPG" else "MKT")
        when = _iso(t.log[0].time) if getattr(t, "log", None) else ""
        upd = _iso(t.log[-1].time) if getattr(t, "log", None) else ""
        return VenueOrder(t.order.orderRef or "", str(t.order.permId or t.order.orderId), str(t.contract.conId),
                          sign * int(t.order.totalQuantity), state, sign * filled,
                          float(t.orderStatus.avgFillPrice) if filled else None, kind, t.order.tif or "DAY",
                          float(t.order.lmtPrice) if t.order.orderType == "LMT" else None, when, upd, st)

    def _trades(self):
        return [t for t in self.ib.trades() if not t.order.account or t.order.account == self.account_id]

    def orders(self) -> list[VenueOrder]:
        self._alive()
        return [self._order(t) for t in self._trades()]

    def find_order(self, client_id: str) -> VenueOrder | None:
        self._alive()
        hits = [t for t in self._trades() if t.order.orderRef == client_id]
        return self._order(hits[-1]) if hits else None

    def place(self, spec: OrderSpec) -> VenueOrder:
        self._alive()
        c = self.lib.Stock(spec.instrument.symbol, "SMART", "USD")
        c.conId = int(spec.instrument.venue_id)
        otype, tif = {"MOO": ("MKT", "OPG"), "MKT": ("MKT", "DAY"), "LMT": ("LMT", "DAY"), "MOC": ("MOC", "DAY")}[spec.kind]
        o = self.lib.Order(action="BUY" if spec.side == Side.BUY else "SELL", totalQuantity=int(spec.qty),
                           orderType=otype, tif=tif, orderRef=spec.client_id, account=self.account_id,
                           outsideRth=False, transmit=True)
        if otype == "LMT":
            o.lmtPrice = float(spec.limit_price)
        return self._order(self.ib.placeOrder(c, o))

    def cancel(self, order: VenueOrder) -> bool:
        self._alive()
        hits = [t for t in self._trades() if t.order.orderRef == order.client_id]
        if not hits:
            return False
        t = hits[-1]
        self.ib.cancelOrder(t.order)
        for _ in range(max(1, int(self.cancel_timeout / 0.1))):
            if t.orderStatus.status in ("Cancelled", "ApiCancelled"):
                return True
            if t.orderStatus.status in ("Filled", "Inactive"):
                return False
            self.ib.sleep(0.1)
        return False

    def fills(self, since: str | None = None) -> list[VenueFill]:
        """``reqExecutions`` re-reads today's executions from IB, so fills while disconnected are found (AC-20.1.8).
        A corrected execution keeps the ``execId`` stem and bumps its last part: the latest revision wins."""
        self._alive()
        out = []
        for f in self.ib.reqExecutions():
            e, cr = f.execution, f.commissionReport
            if e.acctNumber and e.acctNumber != self.account_id:
                continue
            stem, _, rev = e.execId.rpartition(".")
            sign = 1 if e.side in ("BOT", "BUY") else -1
            out.append(VenueFill(stem or e.execId, int(rev, 16) if rev and all(ch in "0123456789abcdefABCDEF"
                                                                               for ch in rev) else 0,
                                 str(e.permId or e.orderId), str(f.contract.conId), sign * int(e.shares),
                                 float(e.price), _iso(f.time or e.time), e.orderRef or "",
                                 float(getattr(cr, "commission", 0.0) or 0.0),
                                 getattr(cr, "currency", "") or "USD", f.contract.currency or "USD"))
        return [x for x in out if since is None or x.time > since]

    def resolve(self, symbol: str) -> list[Instrument]:
        self._alive()
        out = []
        for d in self.ib.reqContractDetails(self.lib.Stock(symbol, "SMART", "USD")):
            c = d.contract
            out.append(Instrument(str(c.conId), symbol, c.secType, c.currency, float(c.multiplier or 1),
                                  float(d.minTick) if getattr(d, "minTick", None) else None, None, c.symbol))
        return out

