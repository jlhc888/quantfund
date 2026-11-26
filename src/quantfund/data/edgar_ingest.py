"""EDGAR ingestion for the SPEC-09 §09.6-§09.8 datasets (network; needs QF_SEC_USER_AGENT).

Every response is archived verbatim by ``EdgarClient(cache_dir=...)`` (raw archive, §09.4). Datasets are written
to the ParquetStore append-only: a new version must contain every row of the previous one unchanged
(``append_only_issues``), so a restatement can only ever ADD a row.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable

import pandas as pd

from quantfund.data.adapters.sec import EdgarClient, filings_frame
from quantfund.data.facts import FactTable, append_only_issues
from quantfund.data.fundamentals import facts_from_companyfacts
from quantfund.data.holdings13f import parse_13f_table
from quantfund.data.insiders import parse_form4

log = logging.getLogger(__name__)
EntityMap = Callable[[str], str | None]


def default_entity(cik: str) -> str:
    return f"CIK{int(cik):010d}"


def _acceptance_map(sub: dict) -> dict[str, pd.Timestamp | None]:
    f = filings_frame(sub)
    return dict(zip(f["accession"], f["acceptance"], strict=True)) if len(f) else {}


def fetch_fundamentals(client: EdgarClient, ciks: Iterable[str], to_entity: EntityMap = default_entity) -> FactTable:
    out = FactTable.empty()
    for cik in ciks:
        acc = _acceptance_map(client.submissions(cik))
        ft, unmapped = facts_from_companyfacts(client.company_facts(cik), to_entity, acc)
        log.info("CIK %s: %d facts, %d unmapped concepts", cik, len(ft), len(unmapped))
        out = out.append(ft)
    return out


def _raw_xml_doc(primary: str) -> str:
    """submissions' primaryDocument for ownership forms points at the XSL-rendered copy ('xslF345X05/x.xml')."""
    return primary.split("/", 1)[1] if primary.startswith("xsl") and "/" in primary else primary


def fetch_form4(client: EdgarClient, issuer_cik: str, since: str | None = None, max_filings: int = 200,
                to_entity: EntityMap = default_entity) -> pd.DataFrame:
    sub = client.submissions(issuer_cik)
    f = filings_frame(sub)
    r = sub.get("filings", {}).get("recent", {})
    f["primary"] = r.get("primaryDocument", [""] * len(f))[: len(f)]
    f = f[f["form"].isin(["4", "4/A"])]
    if since:
        f = f[pd.to_datetime(f["filing_date"]) >= pd.Timestamp(since)]
    frames = []
    for row in f.head(max_filings).itertuples():
        url = (f"{client.BASE_WWW}/Archives/edgar/data/{int(issuer_cik)}/{row.accession.replace('-', '')}/"
               f"{_raw_xml_doc(row.primary)}")
        frames.append(parse_form4(client.get(url), row.accession, row.acceptance, row.filing_date, to_entity))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_13f(client: EdgarClient, filer_cik: str, since: str | None = None, max_filings: int = 40) -> pd.DataFrame:
    sub = client.submissions(filer_cik)
    f = filings_frame(sub)
    f = f[f["form"].isin(["13F-HR", "13F-HR/A"])]
    if since:
        f = f[pd.to_datetime(f["filing_date"]) >= pd.Timestamp(since)]
    frames = []
    for row in f.head(max_filings).itertuples():
        idx = client.filing_index(filer_cik, row.accession)
        items = idx.get("directory", {}).get("item", [])
        tables = [i["name"] for i in items if i.get("name", "").lower().endswith(".xml")
                  and "primary_doc" not in i.get("name", "").lower()]
        if not tables:
            log.warning("13F %s: no information table found", row.accession)
            continue
        url = f"{client.BASE_WWW}/Archives/edgar/data/{int(filer_cik)}/{row.accession.replace('-', '')}/{tables[0]}"
        frames.append(parse_13f_table(client.get(url), filer_cik, row.accession, row.report_date, row.acceptance,
                                      row.filing_date))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def store_append_only(store, name: str, new: FactTable | pd.DataFrame, key: list[str] | None = None) -> int:
    """Write version n+1 = version n ∪ new rows; refuse if any previous row would change or disappear."""
    if isinstance(new, FactTable):
        prev = FactTable.read(store, name) if store.versions(name) else FactTable.empty()
        merged = prev.append(new)
        if issues := append_only_issues(prev, merged):
            raise ValueError(f"{name}: append would rewrite history: {issues[:3]}")
        return merged.write(store, name, {"source": "sec"})
    prev = store.read(name) if store.versions(name) else pd.DataFrame(columns=new.columns)
    key = key or [c for c in new.columns if c not in ("available_at",)]
    merged = pd.concat([prev, new], ignore_index=True).drop_duplicates(subset=key, keep="first")
    if len(merged) < len(prev):
        raise ValueError(f"{name}: append would drop rows")
    return store.write(name, merged.reset_index(drop=True), {"source": "sec"})
