"""Data validation, fail-closed for execution-critical feeds (SPEC-01 §01.2, SPEC-09 §09.9-§09.10; ML4T ch2, ch26).

Rules catch impossible values; only REDUNDANCY (a second source, a canary with a known range, the security
master) catches plausible-but-wrong ones. Each validator declares the defect archetypes it claims to catch in
``ARCHETYPES``; the mutation harness (tests/mutation) plants each archetype and requires it to be caught by the
issue code that names it, with zero issues of those codes on clean data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from quantfund.data.panel import Panel


class Severity(str, Enum):
    ERROR = "ERROR"
    WARN = "WARN"


@dataclass(frozen=True)
class Issue:
    severity: Severity
    check: str
    symbol: str | None
    date: pd.Timestamp | None
    detail: str


@dataclass
class QualityReport:
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(i.severity == Severity.ERROR for i in self.issues)

    def by_check(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.issues:
            out[i.check] = out.get(i.check, 0) + 1
        return out

    def summary(self) -> str:
        return "OK" if not self.issues else ", ".join(f"{k}={v}" for k, v in sorted(self.by_check().items()))


class DataQualityError(RuntimeError):
    pass


def _emit(issues, sev, check, mask: pd.DataFrame, detail: str, limit: int = 50):
    hits = mask.stack()
    hits = hits[hits]
    for (d, s) in list(hits.index)[:limit]:
        issues.append(Issue(sev, check, s, d, detail))


# archetype -> the issue code(s) that must catch it (SPEC-09 §09.10)
ARCHETYPES: dict[str, tuple[str, ...]] = {
    "available_at_shift": ("zero_lag", "fact_before_doc_time"),
    "restatement_overwrite": ("restatement_overwrite",),
    "unit_error_100x": ("unit_scale",),
    "stale_repeated_bar": ("repeated_bar",),
    "survivorship": ("survivorship",),
    "ticker_reuse": ("ticker_reuse",),
}


def validate_panel(
    panel: Panel,
    stale_days: int = 5,
    max_abs_logret: float = 0.5,
    secmaster=None,
) -> QualityReport:
    issues: list[Issue] = []
    df = panel.frame
    o, h, l, c, v = (panel.field(k) for k in ("open", "high", "low", "close", "volume"))

    _emit(issues, Severity.ERROR, "nonpositive_price", (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0), "price <= 0")
    bad = (h < np.maximum(o, c) * (1 - 1e-9)) | (l > np.minimum(o, c) * (1 + 1e-9))
    _emit(issues, Severity.ERROR, "ohlc_inconsistent", bad.fillna(False), "high/low inconsistent with open/close")
    _emit(issues, Severity.ERROR, "negative_volume", (v < 0).fillna(False), "volume < 0")
    # a vendor re-serving yesterday's bar: identical O/H/L/C AND volume (volume > 0 excludes halted names)
    rep = (o == o.shift(1)) & (h == h.shift(1)) & (l == l.shift(1)) & (c == c.shift(1)) & (v == v.shift(1)) & (v > 0)
    _emit(issues, Severity.ERROR, "repeated_bar", rep.fillna(False), "bar identical to the previous session's")
    issues += unit_scale_check(panel)

    # zero-lag: a bar must not be "known" before its session opens (09:30 New York)
    open_utc = (
        pd.to_datetime(df["date"]).dt.tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30)
    ).dt.tz_convert("UTC")
    zl = df[df["available_at"] <= open_utc]
    for _, row in zl.head(50).iterrows():
        issues.append(Issue(Severity.ERROR, "zero_lag", row["symbol"], row["date"], "available_at before session open"))

    # stale close with positive volume
    same = (c.diff() == 0) & (v > 0)
    run = same.apply(lambda s: s.astype(int).groupby((~s).cumsum()).cumsum())
    _emit(issues, Severity.WARN, "stale_price", run >= stale_days, f"close unchanged >= {stale_days} sessions")

    adj = panel.field("close", adjusted=True)
    lr = np.log(adj / adj.shift(1))
    _emit(issues, Severity.WARN, "return_outlier", (lr.abs() > max_abs_logret).fillna(False), "abs adjusted log-return")

    # split suspect: raw jump ~k:1 while adjusted move is small => adj_factor handles it (fine);
    # raw jump ~k:1 AND adjusted jump equally large => missing adjustment
    raw_ratio = c / c.shift(1)
    adj_ratio = adj / adj.shift(1)
    sus = pd.DataFrame(False, index=c.index, columns=c.columns)
    for k in (2, 3, 4, 5, 10):
        near = ((raw_ratio - 1 / k).abs() < 0.02 / k) | ((raw_ratio - k).abs() < 0.02 * k)
        sus |= near & ((adj_ratio - raw_ratio).abs() < 1e-6)
    _emit(issues, Severity.WARN, "split_suspect", sus.fillna(False), "raw ~k:1 jump not adjusted")

    # missing bars inside a symbol's life
    present = c.notna()
    first = present.idxmax()
    last = present[::-1].idxmax()
    for s in c.columns:
        life = present.loc[first[s] : last[s], s]
        for d in life[~life].index[:20]:
            issues.append(Issue(Severity.WARN, "missing_bars", s, d, "gap inside listing life"))
    if secmaster is not None:
        issues += survivorship_check(panel, secmaster) + ticker_reuse_check(panel, secmaster)
    return QualityReport(issues)


# ---------------------------------------------------------------- SPEC-09 §09.9 redundancy checks
def unit_scale_check(panel: Panel, ks=(100, 1000), window: int = 21, tol: float = 0.1) -> list[Issue]:
    """Raw close ≈ k × (or 1/k ×) its trailing median, on a day with no corporate action: a units error
    (cents vs dollars, $ thousands) rather than a market move."""
    c = panel.field("close")
    adj = panel.field("adj_factor")
    med = c.rolling(window, min_periods=5).median().shift(1)
    ratio = c / med
    no_ca = (adj / adj.shift(1) - 1).abs().fillna(0) < 1e-9
    hit = pd.DataFrame(False, index=c.index, columns=c.columns)
    for k in ks:
        hit |= ((ratio / k - 1).abs() < tol) | ((ratio * k - 1).abs() < tol)
    out: list[Issue] = []
    _emit(out, Severity.ERROR, "unit_scale", (hit & no_ca).fillna(False), f"close ~{ks}x its trailing median")
    return out


def cross_source_check(primary: Panel, secondary: Panel, fields=("close",), rel_tol: float = 0.005,
                       err_tol: float = 0.02) -> list[Issue]:
    """Compare RAW values on days where neither source shows a corporate action (vendors time adjustments
    differently). |rel diff| >= err_tol -> ERROR, >= rel_tol -> WARN."""
    out: list[Issue] = []
    a_adj, b_adj = primary.field("adj_factor"), secondary.field("adj_factor")
    calm = ((a_adj / a_adj.shift(1) - 1).abs().fillna(0) < 1e-9) & ((b_adj / b_adj.shift(1) - 1).abs().fillna(0) < 1e-9)
    for f in fields:
        a, b = primary.field(f), secondary.field(f)
        idx, cols = a.index.intersection(b.index), a.columns.intersection(b.columns)
        rel = (b.loc[idx, cols] / a.loc[idx, cols] - 1).abs()  # relative to the primary
        ok = calm.reindex(index=idx, columns=cols).fillna(False)
        _emit(out, Severity.ERROR, "cross_source", ((rel >= err_tol) & ok).fillna(False),
              f"{f} differs from the second source by >= {err_tol:.1%}")
        _emit(out, Severity.WARN, "cross_source", ((rel >= rel_tol) & (rel < err_tol) & ok).fillna(False),
              f"{f} differs from the second source by >= {rel_tol:.1%}")
    return out


# symbol -> field -> (lo, hi). Reviewed quarterly; set per deployment in config (data.canaries).
CANARIES: dict[str, dict[str, tuple[float, float]]] = {}


def canary_check(panel: Panel, canaries: dict[str, dict[str, tuple[float, float]]], asof=None) -> list[Issue]:
    """Known instruments must print inside a sane range on the latest bar <= asof; a missing canary is an ERROR."""
    out: list[Issue] = []
    for sym, rng in canaries.items():
        for f, (lo, hi) in rng.items():
            col = panel.field(f).get(sym) if sym in panel.symbols else None
            col = col.dropna() if col is not None else None
            if col is not None and asof is not None:
                col = col.loc[: pd.Timestamp(asof)]
            if col is None or col.empty:
                out.append(Issue(Severity.ERROR, "canary", sym, None, f"canary {sym} has no {f}"))
                continue
            x = float(col.iloc[-1])
            if not lo <= x <= hi:
                out.append(Issue(Severity.ERROR, "canary", sym, col.index[-1], f"{f}={x:g} outside [{lo:g}, {hi:g}]"))
    return out


# ---------------------------------------------------------------- PIT identity checks (need a security master)
def survivorship_check(panel: Panel, secmaster, min_gap_sessions: int = 5) -> list[Issue]:
    """An entity listed (by ticker) during the panel window must be in the panel for that listed life. A name
    that is absent, or whose history stops well before its delisting, is survivorship bias in the making."""
    out: list[Issue] = []
    if not len(panel):
        return out
    d0, d1 = panel.dates[0], panel.dates[-1]
    c = panel.field("close")
    sm = secmaster.df[secmaster.df["id_type"] == "ticker"]
    for r in sm.itertuples(index=False):
        end = r.valid_to if not pd.isna(r.valid_to) else d1 + pd.Timedelta(days=1)
        if r.valid_from > d1 or end <= d0:
            continue
        life = panel.dates[(panel.dates >= r.valid_from) & (panel.dates < end)]
        if not len(life):
            continue
        have = c[r.id_value].reindex(life).notna() if r.id_value in c.columns else pd.Series(False, index=life)
        if not have.any():
            out.append(Issue(Severity.ERROR, "survivorship", r.id_value, life[0],
                             f"{r.entity} listed {life[0].date()}..{life[-1].date()} but absent from the panel"))
        elif (~have[::-1].cummax()[::-1]).sum() + (~have.cummax()).sum() >= min_gap_sessions:
            first, last = have[have].index[0], have[have].index[-1]
            out.append(Issue(Severity.ERROR, "survivorship", r.id_value, last,
                             f"{r.entity} history {first.date()}..{last.date()} vs listed {life[0].date()}.."
                             f"{life[-1].date()}"))
    return out


def ticker_reuse_check(panel: Panel, secmaster) -> list[Issue]:
    """One panel symbol whose dates resolve to more than one entity: two companies stitched into one series."""
    out: list[Issue] = []
    f = panel.frame[["date", "symbol"]]
    ent = secmaster.resolve_many("ticker", f["symbol"], f["date"])
    g = f.assign(entity=ent.to_numpy()).dropna(subset=["entity"]).groupby("symbol")["entity"]
    for sym, n in g.nunique().items():
        if n > 1:
            sub = f.assign(entity=ent.to_numpy())
            sub = sub[sub["symbol"] == sym].dropna(subset=["entity"])
            switch = sub.loc[sub["entity"] != sub["entity"].shift(1), "date"].iloc[1]
            out.append(Issue(Severity.ERROR, "ticker_reuse", sym, switch,
                             f"{sym} maps to {n} entities ({', '.join(sorted(sub['entity'].unique()))}); split at "
                             f"{switch.date()}"))
    return out


def fail_closed(report: QualityReport) -> None:
    if not report.ok:
        errs = [i for i in report.issues if i.severity == Severity.ERROR]
        raise DataQualityError(f"{len(errs)} data errors, e.g. {errs[0]}")
