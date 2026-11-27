"""SEC EDGAR client and filing timing (SPEC-09 §09.5).

Primary sources carry the right timestamps — the EDGAR *acceptance* time — and vendors usually drop them.
The timing rule is conservative by construction:

* acceptance known:   available_at = acceptance + lag
* acceptance unknown: available_at = filing date 17:30 ET + lag (17:30 is the latest acceptance that still gets
                      that filing date; later submissions are dated the next business day)
* a fact is first DECIDED on at the first session close at or after available_at, and traded at the next open
  (contracts C2/C3).

EDGAR's ``acceptanceDateTime`` carries a "Z" suffix but the clock is US Eastern. We therefore read it as Eastern;
if it were really UTC, Eastern is the later reading, so the error is always on the safe side.

Fair-access rules: a declared User-Agent (read from ``QF_SEC_USER_AGENT``; never hard-coded) and at most
``max_rps`` requests per second (SEC asks for ≤ 10). HTTP 429/503 back off for ``Retry-After``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd

from quantfund.core.calendar import close_time_utc, is_session, next_session

ET = "America/New_York"
UA_ENV = "QF_SEC_USER_AGENT"

Transport = Callable[[str, dict], tuple[int, dict, bytes]]


class EdgarError(RuntimeError):
    pass


def parse_acceptance(value: str | None) -> pd.Timestamp | None:
    """EDGAR acceptanceDateTime ('2023-11-02T18:08:27.000Z' — Eastern despite the Z) -> UTC timestamp."""
    if not value:
        return None
    t = pd.Timestamp(str(value).rstrip("Z").replace("T", " "))
    if t.tzinfo is not None:
        t = t.tz_localize(None)
    return t.tz_localize(ET).tz_convert("UTC")


def filing_available_at(acceptance: pd.Timestamp | None, filing_date: date | str | None,
                        lag: pd.Timedelta = pd.Timedelta(0)) -> pd.Timestamp:
    if acceptance is not None and not pd.isna(acceptance):
        t = pd.Timestamp(acceptance)
        t = t.tz_localize(ET) if t.tzinfo is None else t
        return t.tz_convert("UTC") + lag
    if filing_date is None:
        raise EdgarError("neither acceptance time nor filing date: cannot date this fact")
    d = pd.Timestamp(filing_date).normalize()
    return (d.tz_localize(ET) + pd.Timedelta(hours=17, minutes=30)).tz_convert("UTC") + lag


def first_decision_close(available_at: pd.Timestamp) -> pd.Timestamp:
    """First session whose 16:00 ET close is at or after ``available_at`` (the decision date, normalised)."""
    t = pd.Timestamp(available_at).tz_convert("UTC")
    d = pd.Timestamp(t.tz_convert(ET).date())
    if is_session(d) and close_time_utc(d, lag_minutes=0) >= t:
        return d
    return next_session(d)


class RateLimiter:
    """Minimum spacing 1/max_rps between requests; any 1-second window therefore holds at most max_rps."""

    def __init__(self, max_rps: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if max_rps <= 0:
            raise ValueError("max_rps must be positive")
        self.interval = 1.0 / max_rps
        self.clock, self.sleep = clock, sleep
        self._next = float("-inf")

    def wait(self) -> None:
        now = self.clock()
        if now < self._next:
            self.sleep(self._next - now)
            now = self._next
        self._next = now + self.interval


def _urllib_transport(url: str, headers: dict) -> tuple[int, dict, bytes]:  # pragma: no cover - network
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read() or b""


class EdgarClient:
    BASE_DATA = "https://data.sec.gov"
    BASE_WWW = "https://www.sec.gov"

    def __init__(self, user_agent: str | None = None, max_rps: float = 8.0, cache_dir: Path | str | None = None,
                 transport: Transport | None = None, limiter: RateLimiter | None = None, max_retries: int = 5,
                 sleep: Callable[[float], None] = time.sleep):
        ua = user_agent or os.environ.get(UA_ENV, "")
        if not ua.strip():
            raise EdgarError(f"SEC requires a declared User-Agent: set {UA_ENV} (e.g. 'Org Name contact@org')")
        if max_rps > 10:
            raise EdgarError("SEC fair access: max_rps must be <= 10")
        self.headers = {"User-Agent": ua, "Accept-Encoding": "identity"}
        self.limiter = limiter or RateLimiter(max_rps)
        self.transport = transport or _urllib_transport
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_retries, self.sleep = max_retries, sleep

    @staticmethod
    def cik10(cik: str | int) -> str:
        return f"{int(cik):010d}"

    def get(self, url: str) -> bytes:
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            status, headers, body = self.transport(url, self.headers)
            if status == 200:
                if self.cache_dir is not None:  # raw archive (§09.4): the exact bytes we were served
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    key = hashlib.sha256(url.encode()).hexdigest()[:24]
                    (self.cache_dir / f"{key}.bin").write_bytes(body)
                    (self.cache_dir / f"{key}.json").write_text(json.dumps(
                        {"url": url, "sha256": hashlib.sha256(body).hexdigest(),
                         "fetched_at": pd.Timestamp.now(tz="UTC").isoformat()}))
                return body
            if status in (429, 503) and attempt < self.max_retries:
                ra = {k.lower(): v for k, v in headers.items()}.get("retry-after")
                self.sleep(float(ra) if ra and str(ra).replace(".", "", 1).isdigit() else 2.0 ** attempt)
                continue
            raise EdgarError(f"GET {url} -> HTTP {status}")
        raise EdgarError(f"GET {url}: retries exhausted")

    def get_json(self, url: str) -> dict:
        return json.loads(self.get(url))

    def submissions(self, cik: str | int) -> dict:
        return self.get_json(f"{self.BASE_DATA}/submissions/CIK{self.cik10(cik)}.json")

    def company_tickers(self) -> dict:
        """Today's ticker -> CIK map (no history; SPEC-17 §17.1 cross-check only)."""
        return self.get_json(f"{self.BASE_WWW}/files/company_tickers.json")

    def company_facts(self, cik: str | int) -> dict:
        return self.get_json(f"{self.BASE_DATA}/api/xbrl/companyfacts/CIK{self.cik10(cik)}.json")

    def filing_index(self, cik: str | int, accession: str) -> dict:
        return self.get_json(f"{self.BASE_WWW}/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/index.json")


def filings_frame(submissions: dict) -> pd.DataFrame:
    """Recent filings from a submissions payload with knowledge times (accession, form, filing date, acceptance,
    available_at, first decision date)."""
    r = submissions.get("filings", {}).get("recent", {})
    df = pd.DataFrame({"accession": r.get("accessionNumber", []), "form": r.get("form", []),
                       "filing_date": r.get("filingDate", []), "report_date": r.get("reportDate", []),
                       "acceptance_raw": r.get("acceptanceDateTime", [])})
    if df.empty:
        return df
    df["acceptance"] = [parse_acceptance(x) for x in df["acceptance_raw"]]
    df["available_at"] = [filing_available_at(a, f) for a, f in zip(df["acceptance"], df["filing_date"], strict=True)]
    df["decision_date"] = [first_decision_close(a) for a in df["available_at"]]
    df["cik"] = str(submissions.get("cik", ""))
    return df
