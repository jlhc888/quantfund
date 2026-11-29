"""End-of-day reconciliation against each venue's own record (SPEC-20 §20.6), and the IB Flex client.

Every venue fill must have a journal fill with the same client order id and quantity, and the reverse; end-of-day
positions must match. Breaks are returned as text; the CLI journals them as ``recon_break`` and alerts.

IB Flex (Flex Web Service, verify endpoint and codes in qualification): ``SendRequest?t=<token>&q=<query>&v=3``
returns a reference code; ``GetStatement`` is polled until the statement is ready. Every download is bounded and the
token never appears in an archived URL. Trades must carry ``currency`` and ``fxRateToBase``.
"""

from __future__ import annotations

import time
import urllib.parse
import xml.etree.ElementTree as ET  # noqa: N817
from collections import defaultdict
from collections.abc import Callable

from quantfund.execution.orders import Fill
from quantfund.execution.venues.base import session_bounds_utc

FLEX_BASE = "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService"
FLEX_REQUIRED = ("currency", "fxRateToBase")
IN_PROGRESS = ("1019",)  # "Statement generation in progress"


class FlexError(RuntimeError):
    pass


def session_window(session: str) -> tuple[str, str]:
    """UTC ISO bounds of one New York calendar day (fills of that session, including the auctions)."""
    return session_bounds_utc(session)


def eod_breaks(venue_fills: list[Fill], journal_fills: list[dict], venue_positions: dict[str, int],
               journal_positions: dict[str, int] | None) -> list[str]:
    """AC-20.6.1: fills by client order id in both directions, then positions."""
    v_qty, j_qty = defaultdict(int), defaultdict(int)
    for f in venue_fills:
        v_qty[f.client_order_id or f"(no id) {f.symbol}"] += int(f.qty)
    for f in journal_fills:
        j_qty[f["coid"]] += int(f["qty"])
    out = []
    for coid in sorted(set(v_qty) | set(j_qty)):
        if coid not in j_qty:
            out.append(f"venue fill {coid} qty {v_qty[coid]} is missing from the journal")
        elif coid not in v_qty:
            out.append(f"journal fill {coid} qty {j_qty[coid]} is missing from the venue record")
        elif v_qty[coid] != j_qty[coid]:
            out.append(f"fill quantity for {coid}: venue {v_qty[coid]} vs journal {j_qty[coid]}")
    if journal_positions is not None:
        for s in sorted(set(venue_positions) | set(journal_positions)):
            a, b = int(venue_positions.get(s, 0)), int(journal_positions.get(s, 0))
            if a != b:
                out.append(f"position {s}: venue {a} vs journal {b}")
    return out


# ---------------------------------------------------------------------------------------------------- IB Flex
def redact_url(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    q = [(k, "REDACTED" if k.lower() in ("t", "token") else v) for k, v in urllib.parse.parse_qsl(p.query)]
    return urllib.parse.urlunsplit(p._replace(query=urllib.parse.urlencode(q)))


class FlexClient:
    def __init__(self, token: str, query_id: str, get: Callable[[str], bytes] | None = None,
                 sleep: Callable[[float], None] = time.sleep, max_polls: int = 30, interval: float = 5.0):
        if not token or not query_id:
            raise FlexError("QF_IB_FLEX_TOKEN and QF_IB_FLEX_QUERY are required")
        self.token, self.query_id, self.sleep = token, query_id, sleep
        self.max_polls, self.interval = max_polls, interval
        self.get = get or self._urlopen
        self.requested: list[str] = []  # redacted URLs, safe to archive

    @staticmethod
    def _urlopen(url: str) -> bytes:
        import urllib.request

        req = urllib.request.Request(url, headers={"User-Agent": "quantfund-research/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 — fixed IB host
            return r.read()

    def _fetch(self, url: str) -> ET.Element:
        self.requested.append(redact_url(url))
        return ET.fromstring(self.get(url))

    def download(self) -> bytes:
        """Bounded: at most ``max_polls`` GetStatement polls, then FlexError (AC-20.6.2)."""
        root = self._fetch(f"{FLEX_BASE}/SendRequest?t={self.token}&q={self.query_id}&v=3")
        if (root.findtext("Status") or "") != "Success":
            raise FlexError(f"Flex SendRequest: {root.findtext('ErrorCode')} {root.findtext('ErrorMessage')}")
        ref, base = root.findtext("ReferenceCode"), root.findtext("Url") or f"{FLEX_BASE}/GetStatement"
        for _ in range(self.max_polls):
            url = f"{base}?t={self.token}&q={ref}&v=3"
            self.requested.append(redact_url(url))
            raw = self.get(url)
            node = ET.fromstring(raw)
            if node.tag == "FlexStatementResponse" and (node.findtext("ErrorCode") or "") in IN_PROGRESS:
                self.sleep(self.interval)
                continue
            if node.tag == "FlexStatementResponse":
                raise FlexError(f"Flex GetStatement: {node.findtext('ErrorCode')} {node.findtext('ErrorMessage')}")
            return raw
        raise FlexError(f"Flex statement not ready after {self.max_polls} polls")


def flex_fills(xml: bytes, session: str | None = None) -> list[Fill]:
    """Trades from a Flex statement; refused without ``currency`` and ``fxRateToBase`` (Omega 2.0's lesson)."""
    root = ET.fromstring(xml)
    out = []
    for t in root.iter("Trade"):
        a = t.attrib
        missing = [k for k in FLEX_REQUIRED if k not in a]
        if missing:
            raise FlexError(f"Flex query lacks {missing} on trades: add them in Account Management → Reports → "
                            "Flex Queries")
        day = a.get("tradeDate", "")
        iso_day = f"{day[:4]}-{day[4:6]}-{day[6:8]}" if len(day) == 8 else day
        if session and iso_day != session:
            continue
        qty = int(float(a.get("quantity", 0)))
        if a.get("buySell", "").upper().startswith("SELL") and qty > 0:
            qty = -qty
        out.append(Fill(a.get("orderReference", ""), a.get("symbol", ""), qty, float(a.get("tradePrice", 0)),
                        abs(float(a.get("ibCommission", 0) or 0)), a.get("dateTime", iso_day),
                        currency=a["currency"], commission_currency=a.get("ibCommissionCurrency", a["currency"]),
                        venue="ib:flex"))
    return out


def flex_positions(xml: bytes) -> dict[str, int]:
    root = ET.fromstring(xml)
    return {p.attrib["symbol"]: int(float(p.attrib.get("position", 0))) for p in root.iter("OpenPosition")
            if p.attrib.get("assetCategory", "STK") == "STK"}
