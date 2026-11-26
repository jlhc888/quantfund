"""Data validation, fail-closed for execution-critical feeds (SPEC-01 §01.2; ML4T ch2, ch26; Hands-On ch5)."""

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


def validate_panel(
    panel: Panel,
    stale_days: int = 5,
    max_abs_logret: float = 0.5,
) -> QualityReport:
    issues: list[Issue] = []
    df = panel.frame
    o, h, l, c, v = (panel.field(k) for k in ("open", "high", "low", "close", "volume"))

    _emit(issues, Severity.ERROR, "nonpositive_price", (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0), "price <= 0")
    bad = (h < np.maximum(o, c) * (1 - 1e-9)) | (l > np.minimum(o, c) * (1 + 1e-9))
    _emit(issues, Severity.ERROR, "ohlc_inconsistent", bad.fillna(False), "high/low inconsistent with open/close")
    _emit(issues, Severity.ERROR, "negative_volume", (v < 0).fillna(False), "volume < 0")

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
    return QualityReport(issues)


def fail_closed(report: QualityReport) -> None:
    if not report.ok:
        errs = [i for i in report.issues if i.severity == Severity.ERROR]
        raise DataQualityError(f"{len(errs)} data errors, e.g. {errs[0]}")
