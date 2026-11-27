"""Provider ingestion into the store (SPEC-18): fetch → parse → validate against the schema → append-only write.

One entry point, ``ingest(provider, dataset, symbols, store, ...)``, used by ``quantfund provider-fetch``. Every
frame is validated against ``data.schema`` before it is written, so a provider that changes a field fails loudly
instead of silently writing bad rows.
"""

from __future__ import annotations

import pandas as pd

from quantfund.data import schema
from quantfund.data.providers import equibles, fmp
from quantfund.data.providers.http import JSONClient, ProviderError

DATASETS = {
    "fmp": ("prices", "universe", "profiles", "fundamentals", "insiders", "congress"),
    "equibles": ("prices", "profiles", "fundamentals", "insiders", "congress", "short_interest", "fails_to_deliver",
                 "beneficial_ownership"),
}
TARGET = {"insiders": "form4", "universe": "securities"}  # dataset name in the store
STATEMENTS = ("income-statement", "balance-sheet-statement", "cash-flow-statement")


def _entity(cik, symbol: str) -> str:
    try:
        return f"CIK{int(str(cik)):010d}"
    except (TypeError, ValueError):
        return f"V:{symbol}"


def collect(provider: str, dataset: str, symbols: list[str], c: JSONClient, start=None, end=None,
            now: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """Fetch and parse; returns (frame in the store schema, report). No writes."""
    if dataset not in DATASETS[provider]:
        raise ProviderError(f"{provider} does not provide {dataset}; choose from {DATASETS[provider]}")
    now = now or pd.Timestamp.now(tz="UTC")
    start = pd.Timestamp(start or "2000-01-01")
    end = pd.Timestamp(end or now.tz_convert(None).normalize())
    frames, rep = [], {"provider": provider, "dataset": dataset, "symbols": len(symbols)}
    if provider == "fmp":
        if dataset == "prices":
            for s in symbols:
                f, r = fmp.fetch_prices(c, s, start, end)
                frames.append(f)
                rep[s] = r
        elif dataset == "universe":
            sec, r = fmp.fetch_universe(c, symbols, now.tz_convert(None))
            frames.append(sec)
            rep |= r
        elif dataset == "profiles":
            frames.append(fmp.profile_frame([p for s in symbols for p in c.get("profile", {"symbol": s})], now))
        elif dataset == "fundamentals":
            for s in symbols:
                for st in STATEMENTS:
                    rows = c.get(st, {"symbol": s, "period": "quarter", "limit": 1000})
                    frames.append(fmp.statements_to_facts(rows, st))
        elif dataset == "insiders":
            for s in symbols:
                rows = [r for page in c.paginate_page("insider-trading/search", {"symbol": s}, limit=100) for r in page]
                frames.append(fmp.insider_frame(rows))
        elif dataset == "congress":
            for s in symbols:
                for chamber, path in (("house", "house-trades"), ("senate", "senate-trades")):
                    frames.append(fmp.congress_frame(c.get(path, {"symbol": s}), chamber))
    else:
        profiles = {}
        if dataset != "congress":
            for s in symbols:
                profiles[s] = c.get(f"stocks/{s}")
        if dataset == "prices":
            for s in symbols:
                f, r = equibles.fetch_prices(c, s, start, end)
                frames.append(f)
                rep[s] = {k: v for k, v in r.items() if k != "listing_notice"} | {
                    "delisting": equibles.delisting_from_notice(r.get("listing_notice"))}
        elif dataset == "profiles":
            frames += [equibles.profile_frame(p, now) for p in profiles.values()]
        elif dataset == "fundamentals":
            for s in symbols:
                ent = _entity(profiles[s].get("cik"), s)
                for concept in equibles.CONCEPTS:
                    try:
                        frames.append(equibles.facts_frame(c.get(f"stocks/{s}/financial-facts/{concept}"), concept, ent))
                    except ProviderError as e:  # a concept a company does not report is not fatal
                        rep.setdefault("missing_concepts", []).append(f"{s}:{concept}: {e}"[:160])
        elif dataset == "congress":
            for s in symbols:
                frames.append(equibles.congress_frame(list(c.paginate_offset(
                    "congress/trades", {"ticker": s, "startDate": str(start.date()), "endDate": str(end.date())}))))
        else:
            path, parse = {"insiders": ("insider-transactions", equibles.insider_frame),
                           "short_interest": ("short-interest", equibles.short_interest_frame),
                           "fails_to_deliver": ("fails-to-deliver", equibles.ftd_frame),
                           "beneficial_ownership": ("beneficial-ownership", equibles.beneficial_ownership_frame),
                           }[dataset]
            for s in symbols:
                params = {} if dataset == "beneficial_ownership" else {"startDate": str(start.date()),
                                                                       "endDate": str(end.date())}
                pages = list(c.paginate_offset(f"stocks/{s}/{path}", params))
                frames.append(parse(pages, _entity(profiles[s].get("cik"), s)))
    frames = [f for f in frames if f is not None and len(f)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    rep["rows"] = len(out)
    rep["requests"] = c.requests
    return out, rep


def ingest(provider: str, dataset: str, symbols: list[str], store, c: JSONClient | None = None, **kw
           ) -> tuple[pd.DataFrame, dict]:
    """``collect`` + schema validation + append-only write (prices: a new version; facts: FactTable append)."""
    from quantfund.data.edgar_ingest import store_append_only
    from quantfund.data.facts import FactTable

    c = c or (fmp.client() if provider == "fmp" else equibles.client())
    df, rep = collect(provider, dataset, symbols, c, **kw)
    target = TARGET.get(dataset, dataset)
    if df.empty:
        rep["written"] = None
        return df, rep
    if target == "prices":
        from quantfund.data.adapters.base import Cut, finish_ohlcv

        df = finish_ohlcv(df, Cut()).frame
    if target == "fundamentals":
        ft = FactTable(df)
        if issues := schema.validate(target, ft.df):
            raise ProviderError("; ".join(issues[:5]))
        rep["written"] = store_append_only(store, target, ft)
        return ft.df, rep
    if issues := schema.validate(target, df):
        raise ProviderError("; ".join(issues[:5]))
    meta = {"source": provider, "report": {k: v for k, v in rep.items() if isinstance(v, (int, float, str))}}
    if target in ("prices", "securities", "profiles"):
        rep["written"] = store.write(target, df, meta)
    else:
        rep["written"] = store_append_only(store, target, df, key=list(schema.get(target).key))
    return df, rep
