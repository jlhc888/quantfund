"""Congressional stock trades from House Periodic Transaction Reports (SPEC-17 §17.5).

Mechanism under test (contested): members of Congress may trade on policy information. Ziobrowski et al. found an
edge; Eggers & Hainmueller (2013) found none after correcting the sample. So this is a hypothesis, nothing more.

Sources (public, no key): the House Clerk's yearly index ``<YEAR>FD.zip`` (one ``<Member>`` per filing;
``FilingType`` P = PTR) and each PTR's PDF. Electronic PTRs (DocID 2xxxxxxx) carry a text layer; paper-filed ones
(8xxxxxxx, 9xxxxxxx) are scans and are excluded and counted, never guessed from.

Timing: the House publishes a filing DATE, not a time. A row is ``available_at`` the first session close AFTER the
filing date: conservative by up to a day, never early. Trades are disclosed up to 45 days late (STOCK Act), and a
backtest keyed on the transaction date would see them that early.

Three stages (SPEC-09 §09.4): ``extract`` does all I/O (index ZIP, PDFs, ``pdftotext -layout``) and returns a
bundle of the index XML and each PTR's text, with the PDF sha256s; ``parse_bundle`` is pure. The parsing approach
(layout text, one transaction per line starting with owner/asset/type/dates/amount) follows the MIT-licensed
day-trader-skill ``ptr.py``; this is a rewrite for this codebase.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from quantfund.core.calendar import close_time_utc, next_session

INDEX_URL = "https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{year}FD.zip"
PTR_URL = "https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{year}/{doc_id}.pdf"
USER_AGENT = "quantfund-research/0.1"  # generic: no personal details go to outside services
COLUMNS = ["doc_id", "row", "member", "district", "owner", "asset", "exch_ticker", "asset_type", "type", "tx_date",
           "notification_date", "filed_date", "amount_low", "amount_high", "description", "available_at"]
TYPES = {"P": "purchase", "S": "sale", "S (partial)": "partial_sale", "E": "exchange"}
OWNERS = {"SP": "spouse", "JT": "joint", "DC": "dependent", "": "self"}
Transport = Callable[[str, dict], tuple[int, bytes]]


class CongressError(RuntimeError):
    pass


# ------------------------------------------------------------------ helpers
def _mdy(s: str | None) -> pd.Timestamp | None:
    m = re.match(r"^\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\s*$", s or "")
    if not m:
        return None
    mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    y = y + 2000 if y < 100 else y
    try:
        return pd.Timestamp(year=y, month=mo, day=d)
    except ValueError:
        return None


def is_paper(doc_id: str) -> bool:
    """Electronic PTRs have 8-digit DocIDs starting with 2; paper-filed scans start with 8 or 9."""
    return not str(doc_id).startswith("2")


def available_at(filed: pd.Timestamp) -> pd.Timestamp:
    """First session close strictly after the filing date (the House gives a date, not a time)."""
    return close_time_utc(next_session(pd.Timestamp(filed).normalize()))


# ------------------------------------------------------------------ index
def read_index(data: bytes) -> bytes:
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".xml")]
            if not names:
                raise CongressError(f"no XML in the index ZIP ({z.namelist()})")
            return z.read(names[0])
    return data


def parse_index(xml: bytes | str) -> pd.DataFrame:
    """All filings in a ``<YEAR>FD.xml``: doc_id, filing_type, member ("Last, First"), district, year, filed_date."""
    if isinstance(xml, str):
        xml = xml.encode()
    root = ET.fromstring(xml.lstrip(b"\xef\xbb\xbf"))
    rows = []
    for m in root.iter("Member"):
        f = {c.tag: (c.text or "").strip() for c in m}
        rows.append({"doc_id": f.get("DocID", ""), "filing_type": f.get("FilingType", ""),
                     "member": f"{f.get('Last', '')}, {f.get('First', '')}".strip(", "),
                     "district": f.get("StateDst", ""), "year": int(f.get("Year") or 0),
                     "filed_date": _mdy(f.get("FilingDate"))})
    return pd.DataFrame(rows, columns=["doc_id", "filing_type", "member", "district", "year", "filed_date"])


# ------------------------------------------------------------------ one PTR's text
TXN = re.compile(r"^\s*(?:(?P<owner>SP|JT|DC)\s+)?(?P<asset>\S.*?)\s+(?P<type>S \(partial\)|P|S|E)\s+"
                 r"(?P<tx>\d{2}/\d{2}/\d{4})\s+(?P<notif>\d{2}/\d{2}/\d{4})\s+(?P<amount>\$\S.*?)\s*$")
HEADER = re.compile(r"^\s*(ID\s+Owner\s+Asset|Type\s+Date\b|Type$|Date$|Gains >$|\$200\?$)", re.I)
STOP = re.compile(r"^\s*(\* For the complete|I CERTIFY|Digitally Signed|Filing ID #|I\s+V\s+D\b)", re.I)
LABEL = re.compile(r"^\s*([A-Z])(?:\s+[A-Z])*\s*:\s*(.*)$")  # spaced-out labels: "F S : New", "D : text"
MONEY = re.compile(r"\$([\d,]+)")


def parse_ptr_text(text: str) -> tuple[dict, list[dict]]:
    """Header {name, district, doc_id, signed} and one dict per transaction from ``pdftotext -layout`` text."""
    head: dict = {"name": None, "district": None, "doc_id": None, "signed": None}
    rows: list[dict] = []
    cur: dict | None = None
    mode = None
    for raw in text.splitlines():
        line = raw.rstrip()
        s = line.strip()
        if (m := re.match(r"^Name:\s+(.*)$", s)) and not head["name"]:
            head["name"] = m.group(1).strip()
            continue
        if m := re.match(r"^State/District:\s*(\S+)", s):
            head["district"] = m.group(1)
            continue
        if m := re.search(r"Filing ID #(\d+)", s):
            head["doc_id"] = m.group(1)
            if cur is not None:
                mode = "skip"  # page break inside a row: headers follow, the row may continue
            continue
        if m := re.match(r"^Digitally Signed:.*?,\s*(\d{2}/\d{2}/\d{4})", s):
            head["signed"] = _mdy(m.group(1))
            continue
        t = TXN.match(line)
        if t and _mdy(t.group("tx")) is not None:
            cur = {"owner": OWNERS.get(t.group("owner") or "", t.group("owner") or ""), "_asset": t.group("asset"),
                   "type": TYPES.get(t.group("type"), t.group("type")), "tx_date": _mdy(t.group("tx")),
                   "notification_date": _mdy(t.group("notif")), "_amount": t.group("amount"), "_desc": ""}
            rows.append(cur)
            mode = "asset"
            continue
        if cur is None or not s or HEADER.match(s):
            if mode == "skip" and cur is not None and not s:
                continue
            if not s and mode == "asset" and "[" in cur["_asset"]:
                mode = "labels"
            continue
        if STOP.match(s):
            mode = "done" if not s.startswith("Filing ID") else mode
            continue
        if mode == "done":
            continue
        lab = LABEL.match(line)
        if lab and mode in ("asset", "labels", "desc", "skip"):
            if lab.group(1) == "D":
                cur["_desc"] = lab.group(2).strip()
                mode = "desc"
            else:
                mode = "labels"
            continue
        if mode in ("asset", "skip"):
            parts = re.split(r"\s{2,}", s)
            if cur["_amount"].rstrip().endswith("-") and parts and re.fullmatch(r"\$[\d,]+", parts[-1]):
                cur["_amount"] += " " + parts.pop()
            if parts and parts[0]:
                cur["_asset"] += " " + " ".join(parts)
            mode = "asset"
        elif mode == "desc":
            cur["_desc"] += " " + s
    out = []
    for i, r in enumerate(rows):
        asset = " ".join(r.pop("_asset").split())
        tick = re.findall(r"\(([A-Z][A-Z0-9.\-/]{0,9})\)", asset)
        code = re.findall(r"\[([A-Z]{2})\]", asset)
        name = re.sub(r"\s*\[[A-Z]{2}\]", "", asset)
        if tick:
            name = re.sub(rf"\s*\({re.escape(tick[-1])}\)", "", name)
        nums = [int(x.replace(",", "")) for x in MONEY.findall(r.pop("_amount"))]
        out.append(r | {"row": i, "asset": name.strip(" -"), "exch_ticker": tick[-1].replace("/", ".") if tick else None,
                        "asset_type": code[-1] if code else None,
                        "amount_low": float(nums[0]) if nums else None,
                        "amount_high": float(nums[1]) if len(nums) > 1 else (float(nums[0]) if nums else None),
                        "description": " ".join(r.pop("_desc").split()) or None})
    return head, out


# ------------------------------------------------------------------ bundle (pure) and fetch (I/O)
def parse_bundle(bundle: dict) -> tuple[pd.DataFrame, dict]:
    """Pure: the raw bundle {index_xml, docs: {doc_id: {status, text, pdf_sha256}}} -> (rows, report)."""
    idx = parse_index(bundle["index_xml"])
    ptr = idx[idx["filing_type"] == "P"].set_index("doc_id")
    rows, report = [], {"ptrs": 0, "paper": 0, "no_text": 0, "parsed": 0, "rows": 0, "no_rows": 0}
    for doc_id, d in sorted(bundle.get("docs", {}).items()):
        report["ptrs"] += 1
        if d["status"] != "ok":
            report[d["status"]] = report.get(d["status"], 0) + 1
            continue
        head, tx = parse_ptr_text(d["text"])
        meta = ptr.loc[doc_id] if doc_id in ptr.index else None
        filed = meta["filed_date"] if meta is not None and pd.notna(meta["filed_date"]) else head["signed"]
        if filed is None or not tx:
            report["no_rows"] += 1
            continue
        report["parsed"] += 1
        for r in tx:
            rows.append(r | {"doc_id": doc_id, "member": meta["member"] if meta is not None else head["name"],
                             "district": meta["district"] if meta is not None else head["district"],
                             "filed_date": pd.Timestamp(filed), "available_at": available_at(filed)})
    df = pd.DataFrame(rows, columns=COLUMNS)
    report["rows"] = len(df)
    report["with_ticker"] = int(df["exch_ticker"].notna().sum())
    return df, report


def _urllib(url: str, headers: dict) -> tuple[int, bytes]:  # pragma: no cover - network
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def pdf_text(pdf: bytes) -> str | None:
    exe = shutil.which("pdftotext")
    if not exe:
        raise CongressError("pdftotext not found: brew install poppler (macOS) or apt install poppler-utils")
    out = subprocess.run([exe, "-layout", "-", "-"], input=pdf, capture_output=True, timeout=120)
    return out.stdout.decode("utf-8", "replace") if out.returncode == 0 else None


class HouseClient:
    def __init__(self, transport: Transport | None = None, min_interval: float = 0.5, cache_dir=None,
                 sleep: Callable[[float], None] = time.sleep, to_text: Callable[[bytes], str | None] = pdf_text):
        self.transport, self.min_interval, self.sleep, self.to_text = transport or _urllib, min_interval, sleep, to_text
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._last = 0.0

    def get(self, url: str) -> bytes:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            self.sleep(wait)
        self._last = time.monotonic()
        status, body = self.transport(url, {"User-Agent": USER_AGENT})
        if status != 200:
            raise CongressError(f"GET {url} -> HTTP {status}")
        if self.cache_dir is not None:  # raw archive: the exact bytes served
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / url.rsplit("/", 1)[-1]).write_bytes(body)
        return body

    def extract(self, year: int, since=None, skip: Iterable[str] = (), limit: int | None = None) -> dict:
        """Index + every PTR filed on/after ``since`` that is not in ``skip``. Paper PTRs are listed, not fetched."""
        xml = read_index(self.get(INDEX_URL.format(year=year)))
        idx = parse_index(xml)
        p = idx[(idx["filing_type"] == "P") & ~idx["doc_id"].isin(set(skip))]
        if since is not None:
            p = p[p["filed_date"] >= pd.Timestamp(since)]
        p = p.sort_values("filed_date")
        if limit:
            p = p.tail(limit)
        docs = {}
        for doc_id in p["doc_id"]:
            if is_paper(doc_id):
                docs[doc_id] = {"status": "paper", "text": None, "pdf_sha256": None}
                continue
            pdf = self.get(PTR_URL.format(year=year, doc_id=doc_id))
            text = self.to_text(pdf)
            ok = bool(text) and "Filing ID #" in text
            docs[doc_id] = {"status": "ok" if ok else "no_text", "text": text if ok else None,
                            "pdf_sha256": hashlib.sha256(pdf).hexdigest()}
        return {"year": year, "index_xml": xml.decode("utf-8", "replace"), "docs": docs,
                "fetched_at": pd.Timestamp.now(tz="UTC").isoformat()}


def ingest(client: HouseClient, store, year: int, since=None, limit: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Fetch new PTRs, archive the raw bundle with the dataset, append rows (never rewriting history)."""
    from quantfund.data.edgar_ingest import store_append_only

    prev = store.read("congress") if store.versions("congress") else pd.DataFrame(columns=COLUMNS)
    seen = set(prev["doc_id"].astype(str))
    bundle = client.extract(year, since=since, skip=seen, limit=limit)
    rows, report = parse_bundle(bundle)
    raw = json.dumps(bundle, sort_keys=True).encode()
    store_append_only(store, "congress", rows, key=["doc_id", "row"])
    v = store.versions("congress")[-1]
    store.write(f"congress_raw_{year}_v{v}", pd.DataFrame({"sha256": [hashlib.sha256(raw).hexdigest()]}),
                {"source": "house_clerk", "report": report}, attachments={"raw.json": raw})
    return rows, report
