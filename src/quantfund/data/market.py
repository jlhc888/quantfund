"""Market snapshot for the desk (SPEC-21 §21.1): prices, news, unusual volume, unusual options, Finviz screens.

Network access is confined to a ``Sources`` object (Yahoo Finance through ``yfinance`` by default, plus the Finviz
Elite export when ``QF_FINVIZ_TOKEN`` is set), so the pure parts are tested with injected data. The dashboard never
calls this module; the ``market-snapshot`` job does, and writes versioned datasets the dashboard reads.
"""

from __future__ import annotations

import io
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DATASETS = ("market_prices", "market_news", "unusual_volume", "unusual_options", "finviz_screen")
NEWS_COLS = ["id", "time", "title", "publisher", "link", "tickers"]
OPT_COLS = ["symbol", "contract", "type", "expiry", "strike", "last", "volume", "open_interest", "vol_oi",
            "notional", "iv", "as_of"]


@dataclass
class MarketConfig:
    indices: dict[str, str] = field(default_factory=dict)
    sectors: dict[str, str] = field(default_factory=dict)
    international: dict[str, str] = field(default_factory=dict)
    macro: dict[str, str] = field(default_factory=dict)
    scan: dict[str, str] = field(default_factory=dict)  # symbol -> sector
    options: list[str] = field(default_factory=list)
    news: list[str] = field(default_factory=list)
    thresholds: dict = field(default_factory=dict)
    finviz: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path = "configs/market.yaml") -> MarketConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**{k: raw.get(k) or cls.__dataclass_fields__[k].default_factory() for k in cls.__dataclass_fields__})

    def th(self, key: str, default):
        return type(default)(self.thresholds.get(key, default))

    def price_symbols(self, watchlist: list[str] = ()) -> list[str]:
        out = [*self.indices, *self.sectors, *self.international, *self.macro, *self.scan, *watchlist]
        return list(dict.fromkeys(out))


# ---------------------------------------------------------------------------------------------------- sources
class YahooSources:
    """Yahoo Finance via yfinance (already a project data source). Every call may fail per symbol."""

    def __init__(self):
        import yfinance as yf  # noqa: PLC0415 — optional dependency group `data`

        self.yf = yf

    def history(self, symbols: list[str], period: str = "2y") -> pd.DataFrame:
        raw = self.yf.download(symbols, period=period, auto_adjust=False, group_by="ticker", progress=False,
                               threads=True)
        frames = []
        for s in symbols:
            try:
                sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            sub = sub.dropna(subset=["Close"])
            if sub.empty:
                continue
            frames.append(pd.DataFrame({"date": pd.to_datetime(sub.index).tz_localize(None).normalize(), "symbol": s,
                                        "close": sub["Close"].astype(float).values,
                                        "volume": sub["Volume"].fillna(0).astype(float).values}))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["date", "symbol", "close",
                                                                                          "volume"])

    def news(self, symbol: str) -> list[dict]:
        return list(self.yf.Ticker(symbol).news or [])

    def option_chains(self, symbol: str, n_expiries: int = 2) -> pd.DataFrame:
        t = self.yf.Ticker(symbol)
        rows = []
        for exp in list(t.options or [])[:n_expiries]:
            ch = t.option_chain(exp)
            for kind, df in (("call", ch.calls), ("put", ch.puts)):
                d = df.copy()
                d["type"], d["expiry"] = kind, exp
                rows.append(d)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def finviz_export(filters: str, token: str, get: Callable[[str], bytes] | None = None) -> pd.DataFrame:
    """Finviz Elite CSV export (the operator's own token; verify the URL against the Elite account)."""
    url = f"https://elite.finviz.com/export.ashx?v=111&f={filters}&auth={token}"
    if get is None:
        import urllib.request

        def get(u):
            req = urllib.request.Request(u, headers={"User-Agent": "quantfund-research/0.1"})
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 — fixed Finviz host
                return r.read()
    return pd.read_csv(io.BytesIO(get(url)))


# ---------------------------------------------------------------------------------------------------- pure
def unusual_volume(prices: pd.DataFrame, symbols: list[str], ratio: float = 2.5, window: int = 20,
                   sectors: dict[str, str] | None = None) -> pd.DataFrame:
    """AC-21.1.2: last volume ≥ ``ratio`` × the average of the prior ``window`` sessions."""
    rows = []
    for s, g in prices[prices["symbol"].isin(symbols)].sort_values("date").groupby("symbol"):
        if len(g) < window + 1:
            continue
        v, c = g["volume"].to_numpy(float), g["close"].to_numpy(float)
        avg = v[-window - 1:-1].mean()
        if avg <= 0 or v[-1] < ratio * avg:
            continue
        rows.append({"symbol": s, "date": g["date"].iloc[-1], "volume": v[-1], "avg_volume": avg,
                     "ratio": v[-1] / avg, "return": c[-1] / c[-2] - 1, "sector": (sectors or {}).get(s, "")})
    out = pd.DataFrame(rows, columns=["symbol", "date", "volume", "avg_volume", "ratio", "return", "sector"])
    return out.sort_values("ratio", ascending=False, ignore_index=True)


def unusual_options(chain: pd.DataFrame, symbol: str, as_of, min_volume: int = 500, vol_oi: float = 2.0
                    ) -> pd.DataFrame:
    """AC-21.1.3: volume ≥ ``min_volume`` and ≥ ``vol_oi`` × open interest: positions opened today, by notional."""
    if chain is None or chain.empty:
        return pd.DataFrame(columns=OPT_COLS)
    d = chain.copy()
    d["volume"] = pd.to_numeric(d.get("volume"), errors="coerce").fillna(0)
    d["openInterest"] = pd.to_numeric(d.get("openInterest"), errors="coerce").fillna(0)
    d["lastPrice"] = pd.to_numeric(d.get("lastPrice"), errors="coerce").fillna(0)
    keep = d[(d["volume"] >= min_volume) & (d["volume"] >= vol_oi * d["openInterest"])]
    out = pd.DataFrame({
        "symbol": symbol, "contract": keep.get("contractSymbol", pd.Series("", index=keep.index)).astype(str),
        "type": keep["type"].astype(str), "expiry": keep["expiry"].astype(str), "strike": keep["strike"].astype(float),
        "last": keep["lastPrice"].astype(float), "volume": keep["volume"].astype(float),
        "open_interest": keep["openInterest"].astype(float),
        "vol_oi": keep["volume"] / keep["openInterest"].replace(0, np.nan),
        "notional": keep["volume"] * keep["lastPrice"] * 100,
        "iv": pd.to_numeric(keep.get("impliedVolatility"), errors="coerce"), "as_of": str(as_of)})
    return out.sort_values("notional", ascending=False, ignore_index=True)


def parse_news(items: list[dict], symbol: str) -> pd.DataFrame:
    """AC-21.1.4: Yahoo's old flat items and its newer ``content`` items parse to the same columns."""
    rows = []
    for it in items or []:
        c = it.get("content") if isinstance(it.get("content"), dict) else None
        if c:
            link = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or ""
            t = pd.to_datetime(c.get("pubDate") or c.get("displayTime"), utc=True, errors="coerce")
            rows.append({"id": str(it.get("id") or c.get("id") or link), "time": t, "title": c.get("title", ""),
                         "publisher": (c.get("provider") or {}).get("displayName", ""), "link": link,
                         "tickers": symbol})
        else:
            ts = it.get("providerPublishTime")
            t = pd.to_datetime(ts, unit="s", utc=True, errors="coerce") if ts else pd.NaT
            rows.append({"id": str(it.get("uuid") or it.get("link", "")), "time": t, "title": it.get("title", ""),
                         "publisher": it.get("publisher", ""), "link": it.get("link", ""),
                         "tickers": ",".join(it.get("relatedTickers") or [symbol])})
    return pd.DataFrame(rows, columns=NEWS_COLS)


def merge_news(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=NEWS_COLS)
    df = pd.concat(frames, ignore_index=True)
    df = df[df["title"].astype(str).str.len() > 0]
    agg = df.groupby("id", as_index=False).agg({"time": "first", "title": "first", "publisher": "first",
                                                "link": "first", "tickers": lambda s: ",".join(sorted(set(
                                                    ",".join(s).split(","))))})
    return agg.sort_values("time", ascending=False, ignore_index=True)[NEWS_COLS]


# ---------------------------------------------------------------------------------------------------- snapshot
def snapshot(store, cfg: MarketConfig, sources, watchlist: list[str] = (), now: datetime | None = None,
             env: dict | None = None, finviz_get: Callable[[str], bytes] | None = None) -> dict:
    """Fetch everything and write each dataset as a new version. A failing symbol is recorded, never fatal."""
    env = os.environ if env is None else env
    now = now or datetime.now(UTC)
    wl = [s.upper() for s in watchlist]
    rep: dict = {"fetched_at": now.isoformat(), "written": {}, "errors": {}}

    def write(name: str, df: pd.DataFrame, source: str, errors: list[str]):
        meta = {"source": f"market:{source}", "fetched_at": now.isoformat(), "errors": errors[:50],
                "rows": int(len(df))}
        rep["written"][name] = store.write(name, df.reset_index(drop=True), meta)
        if errors:
            rep["errors"][name] = errors

    syms = cfg.price_symbols(wl)
    errs: list[str] = []
    try:
        px = sources.history(syms)
    except Exception as e:  # noqa: BLE001
        px, errs = pd.DataFrame(columns=["date", "symbol", "close", "volume"]), [f"history: {e!r}"[:200]]
    errs += [f"{s}: no prices" for s in syms if s not in set(px["symbol"])]
    write("market_prices", px, "yahoo", errs)

    scan = list(dict.fromkeys([*cfg.scan, *wl]))
    write("unusual_volume", unusual_volume(px, scan, cfg.th("unusual_volume_ratio", 2.5), sectors=cfg.scan),
          "derived", [])

    frames, errs = [], []
    for s in dict.fromkeys([*cfg.news, *wl]):
        try:
            frames.append(parse_news(sources.news(s), s))
        except Exception as e:  # noqa: BLE001
            errs.append(f"{s}: {e!r}"[:200])
    write("market_news", merge_news(frames), "yahoo", errs)

    opts, errs = [], []
    as_of = now.date().isoformat()
    for s in dict.fromkeys([*cfg.options, *wl]):
        try:
            opts.append(unusual_options(sources.option_chains(s, cfg.th("options_expiries", 2)), s, as_of,
                                        cfg.th("options_min_volume", 500), cfg.th("options_volume_to_oi", 2.0)))
        except Exception as e:  # noqa: BLE001
            errs.append(f"{s}: {e!r}"[:200])
    od = pd.concat([o for o in opts if len(o)], ignore_index=True) if any(len(o) for o in opts) else \
        pd.DataFrame(columns=OPT_COLS)
    write("unusual_options", od.sort_values("notional", ascending=False, ignore_index=True) if len(od) else od,
          "yahoo", errs)

    token = env.get("QF_FINVIZ_TOKEN", "")
    if token:
        fr, errs = [], []
        for name, filters in (cfg.finviz.get("screens") or {}).items():
            try:
                d = finviz_export(filters, token, finviz_get)
                d.insert(0, "screen", name)
                fr.append(d)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{name}: {str(e).replace(token, '[REDACTED]')}"[:200])
        write("finviz_screen", pd.concat(fr, ignore_index=True) if fr else pd.DataFrame(columns=["screen"]),
              "finviz", errs)
    return rep
