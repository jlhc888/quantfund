"""Synthetic filings with PLANTED, correctly-timed signals (SPEC-09 §09.6-§09.8 test bed).

The price generator's latent alpha (``panel.truth["alpha"]``, persistent AR(1)) drives future returns. Here it
also leaks — honestly, with realistic EDGAR delays — into filings:
  * fundamentals: gross profitability (GP/assets) reported in 10-Qs/10-Ks 35-75 days after the quarter;
  * insiders: open-market purchases (code P) are more frequent when alpha is high; filed ≤ 2 business days later;
    plus noise: sales, awards, option exercises, tax withholding, and 10b5-1 plan purchases (uninformative);
  * 13F: "skilled" filers tilt toward high-alpha names; holdings public 30-45 days after quarter end.
A correct point-in-time pipeline finds these signals at their true strength; one that dates facts at the period
end finds an inflated version (a measurable look-ahead). Independent RNG: prices are unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.data.facts import FactTable

ET = "America/New_York"


class FactBundle(dict):
    """Named non-price datasets attached to a Panel (``panel.facts``): FactTables and C5-compatible frames that
    carry ``available_at``. ``as_of(t)`` filters every member to what was known at t."""

    def as_of(self, t) -> FactBundle:
        t = pd.Timestamp(t)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        out = FactBundle()
        for k, v in self.items():
            if isinstance(v, FactTable):
                out[k] = v.as_of(t)
            elif isinstance(v, pd.DataFrame) and "available_at" in v.columns:
                out[k] = v[pd.to_datetime(v["available_at"], utc=True) <= t]
            else:
                out[k] = v
        return out


def _accept(rng, day: pd.Timestamp, lo_days: int, hi_days: int) -> pd.Timestamp:
    d = day + pd.Timedelta(days=int(rng.integers(lo_days, hi_days + 1)))
    local = pd.Timestamp(d.date()).tz_localize(ET) + pd.Timedelta(hours=float(rng.uniform(6.5, 21.5)))
    return local.tz_convert("UTC")


def _alpha_at(panel, sym: str, day: pd.Timestamp) -> float:
    A = panel.truth["alpha"]
    i = A.index.searchsorted(day, side="right")  # alpha in force on the next session (known at the close of day)
    return float(A[sym].iloc[min(i, len(A) - 1)])


def _life(panel, sym):
    c = panel.field("close")[sym].dropna()
    return (c.index[0], c.index[-1]) if len(c) else (None, None)


def synth_fundamentals(panel, seed: int = 0, signal: float = 0.10, noise: float = 0.05,
                       restate_prob: float = 0.05) -> FactTable:
    rng = np.random.default_rng(seed + 501)
    sm = panel.secmaster
    rows = []
    qends = pd.date_range(panel.dates[0], panel.dates[-1], freq="QE")
    for sym in panel.symbols:
        ent = sm.resolve("ticker", sym, _life(panel, sym)[0]) if _life(panel, sym)[0] is not None else None
        if ent is None or ent == "EBENCH":
            continue
        first, last = _life(panel, sym)
        assets = rng.uniform(1e9, 5e10)
        base_gp = rng.uniform(0.15, 0.45)
        ytd: dict[str, float] = {}
        fy_vals: dict[str, float] = {}
        for qe in qends:
            if qe < first or qe > last:
                continue
            q = qe.quarter
            fy_start = pd.Timestamp(year=qe.year, month=1, day=1)
            qs = pd.Timestamp(year=qe.year, month=3 * (q - 1) + 1, day=1)
            assets *= np.exp(rng.normal(0.01, 0.03))
            gpa = base_gp + signal * _alpha_at(panel, sym, qe) + rng.normal(0, noise)  # annualised GP/assets
            gp = gpa * assets / 4
            rev = gp / rng.uniform(0.3, 0.6)
            ni = gp * 0.35 + rng.normal(0, 0.02 * assets / 4)
            cfo = ni * rng.uniform(0.8, 1.3)
            if q == 1:
                ytd = {k: 0.0 for k in ("revenue", "gross_profit", "net_income", "cfo")}
            for k, v in (("revenue", rev), ("gross_profit", gp), ("net_income", ni), ("cfo", cfo)):
                ytd[k] = ytd.get(k, 0.0) + v
            if q < 4:
                acc = _accept(rng, qe, 35, 45)
                doc = f"{ent}-10Q-{qe.date()}"
                for k, v in (("revenue", rev), ("gross_profit", gp), ("net_income", ni)):  # 3-month figures
                    rows.append((ent, f"fund:{k}", qs, qe, v, doc, acc))
                rows.append((ent, "fund:cfo", fy_start, qe, ytd["cfo"], doc, acc))  # cash flow: YTD only
                rows.append((ent, "fund:assets", pd.NaT, qe, assets, doc, acc))
            else:
                acc = _accept(rng, qe, 55, 75)
                doc = f"{ent}-10K-{qe.date()}"
                for k in ("revenue", "gross_profit", "net_income", "cfo"):  # FY only: Q4 must be derived
                    rows.append((ent, f"fund:{k}", fy_start, qe, ytd[k], doc, acc))
                    fy_vals[k] = ytd[k]
                rows.append((ent, "fund:assets", pd.NaT, qe, assets, doc, acc))
                if rng.random() < restate_prob:  # 10-K/A: a later, different number for the same period
                    acc_a = acc + pd.Timedelta(days=int(rng.integers(30, 120)))
                    for k in ("revenue", "gross_profit", "net_income"):
                        rows.append((ent, f"fund:{k}", fy_start, qe, fy_vals[k] * 0.9, f"{doc}-A", acc_a))
    df = pd.DataFrame(rows, columns=["entity", "field", "period_start", "period_end", "value", "doc_id", "doc_time"])
    df["available_at"] = df["doc_time"]
    df["source"], df["source_rank"], df["unit"] = "synthetic", 0, "USD"
    return FactTable(df)


def synth_form4(panel, seed: int = 0, base_rate: float = 0.004, gamma: float = 1.2, n_insiders: int = 6
                ) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 502)
    sm = panel.secmaster
    A = panel.truth["alpha"]
    close = panel.field("close")
    rows = []
    for sym in panel.symbols:
        first, last = _life(panel, sym)
        if first is None or sym not in A.columns:
            continue
        ent = sm.resolve("ticker", sym, first)
        days = close.index[(close.index >= first) & (close.index <= last)]
        a = A[sym].reindex(days).shift(-1).ffill().to_numpy()  # leaklint: allow QL001 generator: insiders know tomorrow's alpha
        p_buy = base_rate * np.exp(gamma * a) / np.exp(gamma**2 / 2)
        for i, d in enumerate(days):
            px = float(close.at[d, sym])
            events = []
            if rng.random() < p_buy[i]:
                events.append(("P", True, False, rng.uniform(500, 20000)))
            if rng.random() < base_rate:
                events.append(("P", True, True, rng.uniform(500, 20000)))  # 10b5-1 plan purchase: no information
            if rng.random() < 2 * base_rate:
                events.append(("S", False, bool(rng.random() < 0.5), rng.uniform(500, 50000)))
            if rng.random() < base_rate:
                events.append((str(rng.choice(["A", "M", "F"])), True, False, rng.uniform(1000, 50000)))
            for code, acq, plan, sh in events:
                acc = _accept(rng, d, 0, 3)
                rows.append({"entity": ent, "owner": f"O{sym}{int(rng.integers(0, n_insiders))}", "code": code,
                             "acquired": acq, "shares": float(round(sh)), "price": px, "raw_price": px,
                             "repaired": False, "value": float(round(sh)) * px, "date": d, "plan": plan,
                             "doc_id": f"F4-{sym}-{d.date()}-{len(rows)}", "doc_time": acc, "available_at": acc})
    return pd.DataFrame(rows)


def synth_13f(panel, seed: int = 0, n_filers: int = 60, k: int | None = None, skill: float = 2.0,
              skilled_share: float = 0.3) -> pd.DataFrame:
    """Each filer holds k names (default 20% of the universe, so the planted tilt has the same strength at any
    universe size)."""
    rng = np.random.default_rng(seed + 503)
    sm = panel.secmaster
    close = panel.field("close")
    A = panel.truth["alpha"]
    qends = pd.date_range(panel.dates[0], panel.dates[-1], freq="QE")
    skilled = rng.random(n_filers) < skilled_share
    rows = []
    for qe in qends:
        d = close.index[close.index <= qe]
        if not len(d):
            continue
        d = d[-1]
        live = [s for s in close.columns if s in A.columns and np.isfinite(close.at[d, s])]
        k_q = k or max(5, len(live) // 5)
        if len(live) < k_q:
            continue
        al = np.array([_alpha_at(panel, s, qe) for s in live])
        for f in range(n_filers):
            score = rng.normal(size=len(live)) + (skill * al if skilled[f] else 0.0)
            pick = np.argsort(-score)[:k_q]
            acc = _accept(rng, qe, 30, 45)
            thousands = qe.year < 2023  # pre-2023 values were reported in $ thousands
            for j in pick:
                s = live[j]
                sh = float(round(rng.uniform(1e4, 1e6)))
                val = sh * float(close.at[d, s])
                cus = sm.ids(sm.resolve("ticker", s, d), "cusip", d)
                rows.append({"filer": str(900000 + f), "cusip": cus[0] if cus else s, "put_call": "", "sh_prn": "SH",
                             "shares": sh, "value": val / 1000 if thousands else val, "units_fixed": False,
                             "period_end": qe, "doc_id": f"13F-{f}-{qe.date()}", "available_at": acc})
    df = pd.DataFrame(rows)
    # unit repair exactly as parse_13f_table does, per filing
    for doc, g in df.groupby("doc_id"):
        if float((g["value"] / g["shares"]).median()) < 1.0:
            df.loc[g.index, "value"] *= 1000.0
            df.loc[g.index, "units_fixed"] = True
    return df


def synth_congress(panel, seed: int = 0, n_members: int = 40, rate: float = 0.01, skill: float = 2.0,
                   noise_share: float = 0.25) -> pd.DataFrame:
    """House PTR rows (SPEC-17 §17.5): a member trades a name with probability ``rate`` per session; the side leans
    toward the sign of the latent alpha (``skill`` = 0 is pure noise). Trades are disclosed 5-45 days later and are
    ``available_at`` the first session close after the filing date. ``noise_share`` of rows are non-stock assets
    or unknown tickers, so the resolution report has something to count."""
    from quantfund.data.congress import available_at

    rng = np.random.default_rng(seed + 731)
    A = panel.truth["alpha"]
    close = panel.field("close")
    syms = [s for s in panel.symbols if s in A.columns]
    alive = close[syms].notna().to_numpy()
    a = A[syms].shift(-1).reindex(close.index).ffill().to_numpy()  # leaklint: allow QL001 generator: members know tomorrow's alpha
    hit = (rng.random(alive.shape) < rate) & alive
    rows = []
    sd = np.nanstd(a) or 1.0
    for i, j in zip(*np.nonzero(hit), strict=True):
        d = close.index[i]
        p_buy = 1 / (1 + np.exp(-skill * a[i, j] / sd))
        typ = "purchase" if rng.random() < p_buy else str(rng.choice(["sale", "partial_sale"]))
        lo = float(rng.choice([1001, 15001, 50001, 100001]))
        filed = d + pd.Timedelta(days=int(rng.integers(5, 46)))
        r = {"doc_id": f"2{seed:02d}{len(rows):06d}", "row": 0, "member": f"Member{int(rng.integers(n_members)):02d}",
             "district": "XX00", "owner": str(rng.choice(["self", "spouse", "joint"])), "asset": syms[j],
             "exch_ticker": syms[j], "asset_type": "ST", "type": typ, "tx_date": d,
             "notification_date": d + pd.Timedelta(days=int(rng.integers(0, 5))), "filed_date": filed,
             "amount_low": lo, "amount_high": {1001: 15000.0, 15001: 50000.0, 50001: 100000.0, 100001: 250000.0}[lo],
             "description": None, "available_at": available_at(filed)}
        u = rng.random()
        if u < noise_share / 2:
            r |= {"asset_type": "OT", "exch_ticker": None, "asset": "Some Fund LP"}
        elif u < noise_share:
            r |= {"exch_ticker": "ZZZZ", "asset": "Unknown Corp"}
        rows.append(r)
    from quantfund.data.congress import COLUMNS

    return pd.DataFrame(rows, columns=COLUMNS)


def attach_synthetic_facts(panel, seed: int = 0) -> None:
    panel.facts = FactBundle(fundamentals=synth_fundamentals(panel, seed), form4=synth_form4(panel, seed),
                             holdings13f=synth_13f(panel, seed), congress=synth_congress(panel, seed))


__all__ = ["FactBundle", "attach_synthetic_facts", "synth_13f", "synth_congress", "synth_form4", "synth_fundamentals"]
