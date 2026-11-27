"""CUSIP -> FIGI / ticker mapping via OpenFIGI (SPEC-17 §17.1).

13F tables and Schedule 13D/G identify securities by CUSIP, never by ticker. OpenFIGI (free; an optional API key in
``QF_OPENFIGI_KEY`` raises the limits) maps a CUSIP to its FIGI and current US ticker. Rules:
  * a CUSIP with a bad check digit is rejected before any request;
  * the exact response bytes go to the raw archive (SPEC-09 §09.4), so a mapping can be re-derived offline;
  * an unmapped CUSIP is reported and counted, never guessed.
OpenFIGI answers with TODAY's ticker. ``cusip_rows`` turns a mapping into security-master rows whose interval is the
span in which the CUSIP was actually observed in filings, resolved to an entity through the point-in-time master.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from quantfund.data.secmaster import COLUMNS, SecurityMaster

KEY_ENV = "QF_OPENFIGI_KEY"
URL = "https://api.openfigi.com/v3/mapping"
Transport = Callable[[str, dict, bytes], tuple[int, dict, bytes]]


class OpenFIGIError(RuntimeError):
    pass


def cusip_check_digit(base8: str) -> int:
    total = 0
    for i, ch in enumerate(base8.upper()):
        if ch.isdigit():
            v = int(ch)
        elif ch.isalpha():
            v = ord(ch) - ord("A") + 10
        elif ch == "*":
            v = 36
        elif ch == "@":
            v = 37
        elif ch == "#":
            v = 38
        else:
            raise ValueError(f"bad CUSIP character {ch!r}")
        if i % 2 == 1:
            v *= 2
        total += v // 10 + v % 10
    return (10 - total % 10) % 10


def valid_cusip(c: str) -> bool:
    c = str(c).strip().upper()
    if len(c) != 9 or not c[8].isdigit():
        return False
    try:
        return cusip_check_digit(c[:8]) == int(c[8])
    except ValueError:
        return False


def _urllib_transport(url: str, headers: dict, body: bytes) -> tuple[int, dict, bytes]:  # pragma: no cover - network
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read() or b""


class OpenFIGIClient:
    def __init__(self, api_key: str | None = None, transport: Transport | None = None,
                 cache_dir: str | Path | None = None, sleep: Callable[[float], None] = time.sleep,
                 max_retries: int = 4):
        self.key = api_key if api_key is not None else os.environ.get(KEY_ENV, "")
        # documented limits: without a key 25 requests/min and 10 jobs/request; with a key 25 requests/6 s, 100 jobs
        self.batch = 100 if self.key else 10
        self.min_interval = 6.0 / 25 if self.key else 60.0 / 25
        self.transport = transport or _urllib_transport
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.sleep, self.max_retries = sleep, max_retries
        self._last = 0.0

    def _post(self, jobs: list[dict]) -> list[dict]:
        body = json.dumps(jobs).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["X-OPENFIGI-APIKEY"] = self.key
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            status, hdrs, raw = self.transport(URL, headers, body)
            if status == 200:
                if self.cache_dir is not None:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    k = hashlib.sha256(body).hexdigest()[:24]
                    (self.cache_dir / f"{k}.request.json").write_bytes(body)
                    (self.cache_dir / f"{k}.response.json").write_bytes(raw)
                out = json.loads(raw)
                if len(out) != len(jobs):
                    raise OpenFIGIError(f"OpenFIGI returned {len(out)} results for {len(jobs)} jobs")
                return out
            if status == 429 and attempt < self.max_retries:
                self.sleep(float({k.lower(): v for k, v in hdrs.items()}.get("ratelimit-reset", 2 ** attempt)))
                continue
            raise OpenFIGIError(f"OpenFIGI HTTP {status}: {raw[:200]!r}")
        raise OpenFIGIError("OpenFIGI: retries exhausted")

    def map_cusips(self, cusips: Iterable[str], exch_code: str = "US") -> tuple[pd.DataFrame, pd.DataFrame]:
        """Returns (mapped, unmapped). mapped: cusip, figi, composite_figi, ticker, name, exch_code, security_type,
        market_sector. unmapped: cusip, reason (bad_check_digit | not_found | error text)."""
        uniq = sorted({str(c).strip().upper() for c in cusips})
        bad = [c for c in uniq if not valid_cusip(c)]
        good = [c for c in uniq if valid_cusip(c)]
        mapped, unmapped = [], [{"cusip": c, "reason": "bad_check_digit"} for c in bad]
        for i in range(0, len(good), self.batch):
            chunk = good[i: i + self.batch]
            res = self._post([{"idType": "ID_CUSIP", "idValue": c, "exchCode": exch_code} for c in chunk])
            mapped_, unmapped_ = parse_response(chunk, res)
            mapped += mapped_
            unmapped += unmapped_
        cols = ["cusip", "figi", "composite_figi", "ticker", "name", "exch_code", "security_type", "market_sector"]
        return pd.DataFrame(mapped, columns=cols), pd.DataFrame(unmapped, columns=["cusip", "reason"])


def parse_response(cusips: list[str], results: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pure: one OpenFIGI result per job. Several listings for one CUSIP: prefer common stock, then the first."""
    mapped, unmapped = [], []
    for c, r in zip(cusips, results, strict=True):
        data = r.get("data") or []
        if not data:
            unmapped.append({"cusip": c, "reason": "not_found" if "warning" in r else str(r.get("error", "empty"))})
            continue
        best = next((d for d in data if (d.get("securityType") or "").lower() in ("common stock", "equity")), data[0])
        mapped.append({"cusip": c, "figi": best.get("figi"), "composite_figi": best.get("compositeFIGI"),
                       "ticker": (best.get("ticker") or "").upper() or None, "name": best.get("name"),
                       "exch_code": best.get("exchCode"), "security_type": best.get("securityType"),
                       "market_sector": best.get("marketSector")})
    return mapped, unmapped


def cusip_rows(mapping: pd.DataFrame, observed: pd.DataFrame, sm: SecurityMaster
               ) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Security-master rows for CUSIPs. ``observed``: cusip, first_seen, last_seen (from filings). The entity is the
    holder of the mapped exchange ticker on ``last_seen`` (OpenFIGI's ticker is today's), so a CUSIP last seen
    before its ticker was reused never lands on the new company. Unresolvable CUSIPs are reported."""
    m = observed.merge(mapping[["cusip", "ticker", "figi"]], on="cusip", how="left")
    rows, issues = [], []
    for r in m.itertuples(index=False):
        if not r.ticker or pd.isna(r.ticker):
            issues.append(("cusip_unmapped", r.cusip))
            continue
        ent = sm.resolve("exch_ticker", r.ticker, r.last_seen)
        if ent is None:
            issues.append(("cusip_unresolved", f"{r.cusip} -> {r.ticker} not live on {pd.Timestamp(r.last_seen).date()}"))
            continue
        a = pd.Timestamp(r.first_seen).normalize()
        b = pd.Timestamp(r.last_seen).normalize() + pd.Timedelta(days=1)
        rows.append((ent, "cusip", r.cusip, a, b, "openfigi+observed"))
        if r.figi:
            rows.append((ent, "figi", r.figi, a, b, "openfigi+observed"))
    return pd.DataFrame(rows, columns=COLUMNS), issues
