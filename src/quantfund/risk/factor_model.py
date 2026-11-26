"""Cross-sectional fundamental factor risk model (SPEC-10; toraniko joint WLS, Barra USE4 conventions).

First principle — estimation error: a sample covariance of N names has N(N+1)/2 free parameters, most of them
noise when T is not ≫ N, and an optimiser amplifies exactly that noise. A factor model Σ = B F Bᵀ + D has
K(K+1)/2 + N parameters, so it is far better conditioned.

Timing (contracts C2/C3): exposures B_t use data known at the close of t. The factor return "of date t" is
estimated from the NEXT-OPEN return r_{t+1→t+2} — the return a book decided at close t actually earns — so model
and P&L agree. That return is only known at the open of t+2, so a risk model built at close t uses factor returns
of dates ≤ t−2 sessions.

Fixes relative to toraniko: one joint WLS (not two-step); residuals taken from RAW returns (the regression is fit
on Huber-clipped returns for robustness); a covariance layer (EWMA + Newey-West); point-in-time sectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from quantfund.data.panel import Panel

STYLES = ("size", "momentum", "reversal", "volatility", "liquidity", "beta")
OTHER = "SECTOR_OTHER"


@dataclass(frozen=True)
class FactorModelConfig:
    styles: tuple[str, ...] = STYLES
    weight: Literal["sqrt_mcap", "inv_spec_var"] = "sqrt_mcap"
    winsor: float = 0.01
    huber_c: float | None = 1.345  # None: fit on raw returns
    hl_vol: int = 90
    hl_corr: int = 480
    nw_lags: int = 2
    hl_spec: int = 90
    spec_shrink: float = 0.3  # Bayesian shrinkage of specific variance toward its size-decile mean
    min_sector_names: int = 10
    min_names: int = 20
    min_history: int = 60  # factor-return observations needed before a risk model is built


# ---------------------------------------------------------------- reference data by symbol
def symbol_field(panel: Panel, ref, sm, field_: str) -> pd.DataFrame:
    """date × symbol view of a reference field, mapping each (symbol, date) to its entity through the security
    master (or symbol == entity when no master is given)."""
    dates, syms = panel.dates, panel.symbols
    by_ent = ref.value_on(field_, dates)
    if sm is None:
        return by_ent.reindex(columns=syms)
    long = panel.frame[["date", "symbol"]]
    ent = sm.resolve_many("ticker", long["symbol"], long["date"])
    look = by_ent.stack(future_stack=True)
    vals = [look.get((d, e), np.nan) if e is not None else np.nan for d, e in zip(long["date"], ent, strict=True)]
    return (pd.DataFrame({"date": long["date"].to_numpy(), "symbol": long["symbol"].to_numpy(), "v": vals})
            .pivot(index="date", columns="symbol", values="v").reindex(index=dates, columns=syms))


# ---------------------------------------------------------------- styles (all causal: data <= t)
def raw_styles(panel: Panel, mcap: pd.DataFrame | None, styles=STYLES) -> dict[str, pd.DataFrame]:
    adjc = panel.field("close", adjusted=True)
    r = adjc.pct_change(fill_method=None)
    lr = np.log(adjc / adjc.shift(1))
    out: dict[str, pd.DataFrame] = {}
    if "size" in styles and mcap is not None:
        out["size"] = np.log(mcap.where(mcap > 0))
    if "momentum" in styles:
        out["momentum"] = lr.shift(21).rolling(231, min_periods=200).sum()  # t-252 .. t-21
    if "reversal" in styles:
        out["reversal"] = -(adjc / adjc.shift(21) - 1)
    if "volatility" in styles:
        out["volatility"] = r.ewm(span=63, min_periods=42).std()
    if "liquidity" in styles:
        out["liquidity"] = np.log((panel.field("close") * panel.field("volume")).rolling(63, min_periods=21).median())
    if "beta" in styles:
        w = (mcap if mcap is not None else pd.DataFrame(1.0, index=r.index, columns=r.columns)).shift(1)
        w = w.where(r.notna())
        mkt = (r * w).sum(axis=1) / w.sum(axis=1)
        cov = r.rolling(252, min_periods=126).cov(mkt)
        out["beta"] = cov.div(mkt.rolling(252, min_periods=126).var(), axis=0)
    return out


def standardise(x: pd.Series, capw: pd.Series, winsor: float) -> pd.Series:
    """Winsorise, then centre on the CAP-WEIGHTED mean and scale by the EQUAL-WEIGHTED std, so the cap-weighted
    market has zero exposure to every style."""
    x = x.dropna()
    if len(x) < 3:
        return x * np.nan
    lo, hi = x.quantile(winsor), x.quantile(1 - winsor)
    x = x.clip(lo, hi)
    w = capw.reindex(x.index).fillna(0)
    mu = (x * w).sum() / w.sum() if w.sum() > 0 else x.mean()
    sd = x.std(ddof=0)
    return (x - mu) / sd if sd > 0 else x * 0.0


# ---------------------------------------------------------------- one cross-section
@dataclass
class CrossSection:
    f: pd.Series  # market, sector labels, styles
    resid: pd.Series  # raw y − B f
    r2: float
    weights: pd.Series


def cross_section_wls(y: pd.Series, styles: pd.DataFrame, sectors: pd.Series | None, weights: pd.Series,
                      capw: pd.Series, huber_c: float | None = 1.345) -> CrossSection:
    """Joint WLS of y on [market, sector dummies, styles] with the constraint Σ_s capw_s f_s = 0, imposed by the
    change of variables f_sector = R g (R: S × (S−1)). Fit on Huber-clipped y; residuals from raw y."""
    idx = y.index
    W = weights.reindex(idx).to_numpy(float)
    Xs = styles.reindex(idx).to_numpy(float) if styles.shape[1] else np.zeros((len(idx), 0))
    cols_style = list(styles.columns)
    if sectors is not None and sectors.nunique() > 1:
        labs = sorted(sectors.unique())
        D = (sectors.to_numpy()[:, None] == np.array(labs)[None, :]).astype(float)
        cw = np.array([capw.reindex(idx)[sectors == s].sum() for s in labs], float)
        cw = cw / cw.sum()
        R = np.vstack([np.eye(len(labs) - 1), -cw[:-1][None, :] / cw[-1]])
        X = np.column_stack([np.ones(len(idx)), D @ R, Xs])
    else:
        labs, R = [], None
        X = np.column_stack([np.ones(len(idx)), Xs])
    yv = y.to_numpy(float)
    yfit = yv
    if huber_c is not None:
        med = np.median(yv)
        mad = 1.4826 * np.median(np.abs(yv - med))
        if mad > 0:
            yfit = np.clip(yv, med - huber_c * 3 * mad, med + huber_c * 3 * mad)
    sw = np.sqrt(W)
    coef, *_ = np.linalg.lstsq(X * sw[:, None], yfit * sw, rcond=None)
    if R is not None:
        fsec = R @ coef[1 : len(labs)]
        f = np.r_[coef[0], fsec, coef[len(labs):]]
        names = ["market", *labs, *cols_style]
        B = np.column_stack([np.ones(len(idx)), D, Xs])
    else:
        f, names, B = coef, ["market", *cols_style], X
    resid = yv - B @ f
    ss = (W * (yv - np.average(yv, weights=W)) ** 2).sum()
    r2 = 1 - (W * resid**2).sum() / ss if ss > 0 else np.nan
    return CrossSection(pd.Series(f, index=names), pd.Series(resid, index=idx), float(r2), weights.reindex(idx))


# ---------------------------------------------------------------- covariance pieces
def _ewma_weights(n: int, hl: float) -> np.ndarray:
    w = 0.5 ** (np.arange(n)[::-1] / hl)
    return w / w.sum()


def factor_covariance(f: pd.DataFrame, hl_vol: int = 90, hl_corr: int = 480, nw_lags: int = 2) -> pd.DataFrame:
    """EWMA covariance with separate half-lives for volatilities and correlations, plus a Newey-West (Bartlett)
    adjustment for serial correlation of daily factor returns. Daily units."""
    x = f.fillna(0.0).to_numpy(float)
    n = len(x)

    def nw(hl):
        w = _ewma_weights(n, hl)
        xc = x - (w[:, None] * x).sum(0)
        G = (xc * w[:, None]).T @ xc
        for lag in range(1, nw_lags + 1):
            wl = w[lag:] / w[lag:].sum()
            Gl = (xc[lag:] * wl[:, None]).T @ xc[:-lag]
            G = G + (1 - lag / (nw_lags + 1)) * (Gl + Gl.T)
        return (G + G.T) / 2

    Gv, Gc = nw(hl_vol), nw(hl_corr)
    sd_v = np.sqrt(np.clip(np.diag(Gv), 0, None))
    sd_c = np.sqrt(np.clip(np.diag(Gc), 1e-300, None))
    corr = Gc / np.outer(sd_c, sd_c)
    np.fill_diagonal(corr, 1.0)
    F = corr * np.outer(sd_v, sd_v)
    ev, V = np.linalg.eigh((F + F.T) / 2)
    F = (V * np.clip(ev, 0, None)) @ V.T
    return pd.DataFrame(F, index=f.columns, columns=f.columns)


def specific_variance(eps: pd.DataFrame, size: pd.Series | None, hl: int = 90, shrink: float = 0.3,
                      floor_q: float = 0.05, nw_lags: int = 0) -> pd.Series:
    """EWMA of ε² per name (+ Newey-West autocovariance terms, as for F), shrunk toward the mean of its size
    decile, floored at the 5th percentile."""
    e = eps.to_numpy(float)
    w = 0.5 ** (np.arange(len(e))[::-1] / hl)

    def wmean(x):
        num = (np.nan_to_num(x) * w[-len(x):, None]).sum(0)
        den = (np.isfinite(x) * w[-len(x):, None]).sum(0)
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

    v = wmean(e**2)
    for lag in range(1, nw_lags + 1):
        if len(e) > lag:
            v = v + 2 * (1 - lag / (nw_lags + 1)) * np.nan_to_num(wmean(e[lag:] * e[:-lag]))
    D = pd.Series(np.clip(v, 0, None), index=eps.columns)
    if size is not None and size.notna().sum() >= 10:
        s = size.reindex(D.index)
        dec = pd.qcut(s.rank(method="first"), 10, labels=False)
        prior = D.groupby(dec).transform("mean")
        D = ((1 - shrink) * D + shrink * prior).fillna(prior)
    D = D.fillna(D.median())
    return D.clip(lower=D.quantile(floor_q))


# ---------------------------------------------------------------- risk model
@dataclass
class RiskModel:
    B: pd.DataFrame  # symbol × factor
    F: pd.DataFrame  # factor × factor (daily)
    D: pd.Series  # specific variance (daily)
    asof: pd.Timestamp

    def cov(self, names=None) -> pd.DataFrame:
        B = self.B if names is None else self.B.reindex(names).fillna(0.0)
        D = self.D.reindex(B.index).fillna(self.D.median())
        S = B.to_numpy() @ self.F.to_numpy() @ B.to_numpy().T + np.diag(D.to_numpy())
        return pd.DataFrame((S + S.T) / 2, index=B.index, columns=B.index)

    def exposures(self, w: pd.Series) -> pd.Series:
        return self.B.reindex(w.index).fillna(0.0).T @ w

    def vol(self, w: pd.Series) -> float:
        S = self.cov(list(w.index))
        return float(np.sqrt(w.to_numpy() @ S.to_numpy() @ w.to_numpy()))

    def risk_decomp(self, w: pd.Series) -> dict:
        x = self.exposures(w)
        fv = float(x.to_numpy() @ self.F.to_numpy() @ x.to_numpy())
        sv = float((w.pow(2) * self.D.reindex(w.index).fillna(self.D.median())).sum())
        contrib = x * (self.F.to_numpy() @ x.to_numpy())
        return {"total_var": fv + sv, "factor_var": fv, "specific_var": sv,
                "factor_share": fv / (fv + sv) if fv + sv > 0 else np.nan,
                "factor_contrib": contrib.sort_values(key=np.abs, ascending=False)}


def bias_statistic(r_p: pd.Series, pred_vol: pd.Series, window: int = 252) -> pd.Series:
    """Rolling std of r_t / σ̂_{t-1}: ≈ 1 when the forecast is calibrated, > 1 when risk is under-forecast."""
    z = r_p / pred_vol.shift(1)
    return z.rolling(window, min_periods=window // 2).std()


@dataclass
class FactorModel:
    """Fit once over a panel; ask for B_t and RiskModel(asof) with point-in-time discipline."""

    panel: Panel
    ref: object | None = None
    sm: object | None = None
    cfg: FactorModelConfig = field(default_factory=FactorModelConfig)
    mcap: pd.DataFrame | None = None
    styles_: dict[str, pd.DataFrame] = field(default_factory=dict)
    sectors_: pd.DataFrame | None = None
    f: pd.DataFrame | None = None
    eps: pd.DataFrame | None = None
    r2: pd.Series | None = None

    def __post_init__(self):
        p, c = self.panel, self.cfg
        if self.mcap is None and self.ref is not None:
            from quantfund.data.reference import market_cap

            self.mcap = market_cap(p, self.ref, self.sm)
        styles = c.styles if self.mcap is not None else tuple(s for s in c.styles if s != "size")
        self.styles_ = raw_styles(p, self.mcap, styles)
        if self.ref is not None and "sector" in set(self.ref.df["field"]):
            self.sectors_ = symbol_field(p, self.ref, self.sm, "sector")
        bench = getattr(p, "benchmark_symbol", None) or "BENCH"
        self.universe = [s for s in p.symbols if s != bench]

    # ---- exposures
    def _capw(self, t) -> pd.Series:
        if self.mcap is not None:
            m = self.mcap.loc[t].reindex(self.universe)
        else:
            m = (self.panel.field("close") * self.panel.field("volume")).rolling(63, min_periods=21).median().loc[t]
            m = m.reindex(self.universe)
        return m.where(m > 0)

    def sector_groups(self, t, names) -> pd.Series | None:
        if self.sectors_ is None:
            return None
        s = self.sectors_.loc[t].reindex(names)
        counts = s.value_counts()
        small = counts[counts < self.cfg.min_sector_names].index
        return s.where(~s.isin(small), OTHER)

    def style_exposures(self, t) -> pd.DataFrame:
        """Standardised style exposures of eligible names at the close of t (symbol × style)."""
        capw = self._capw(t)
        cols = {k: standardise(v.loc[t].reindex(self.universe), capw, self.cfg.winsor) for k, v in self.styles_.items()}
        X = pd.DataFrame(cols).reindex(self.universe)
        ok = X.notna().all(axis=1) & capw.notna()
        if self.sectors_ is not None:
            ok &= self.sectors_.loc[t].reindex(self.universe).notna()
        return X[ok]

    def exposures(self, t) -> pd.DataFrame:
        """B_t: symbol × [market, sector labels, styles]."""
        X = self.style_exposures(t)
        B = pd.DataFrame({"market": 1.0}, index=X.index)
        if self.sectors_ is not None:
            raw = self.sectors_.loc[t].reindex(X.index)
            B = B.join(pd.get_dummies(raw).astype(float))
        return B.join(X)

    # ---- estimation
    def next_open_returns(self) -> pd.DataFrame:
        o = self.panel.field("open", adjusted=True)
        return (o.shift(-2) / o.shift(-1) - 1).reindex(columns=self.universe)  # leaklint: allow QL001 label: realised next-open return, used only for dates <= asof-2

    def fit(self, start=None, end=None) -> FactorModel:
        y_all = self.next_open_returns()
        dates = self.panel.dates
        dates = dates[(dates >= pd.Timestamp(start)) if start is not None else slice(None)]
        if end is not None:
            dates = dates[dates <= pd.Timestamp(end)]
        fs, es, r2 = {}, {}, {}
        for t in dates:
            X = self.style_exposures(t)
            y = y_all.loc[t].reindex(X.index).dropna()
            if len(y) < self.cfg.min_names:
                continue
            X = X.loc[y.index]
            capw = self._capw(t).reindex(y.index)
            w = np.sqrt(capw) if self.cfg.weight == "sqrt_mcap" else capw * 0 + 1
            groups = self.sector_groups(t, y.index)
            cs = cross_section_wls(y, X, groups, w, capw, self.cfg.huber_c)
            f = cs.f
            if groups is not None and self.sectors_ is not None:  # map merged groups back to original labels
                raw = self.sectors_.loc[t].reindex(y.index)
                for lab in raw.unique():
                    grp = groups[raw == lab].iloc[0]
                    f[lab] = f.get(grp, 0.0)
                f = f.drop(OTHER, errors="ignore")
            fs[t], es[t], r2[t] = f, cs.resid, cs.r2
        self.f = pd.DataFrame(fs).T.sort_index()
        self.eps = pd.DataFrame(es).T.reindex(columns=self.universe).sort_index()
        self.r2 = pd.Series(r2).sort_index()
        return self

    def usable_until(self, asof) -> pd.Timestamp | None:
        """Last exposure date whose next-open factor return is known at the close of ``asof`` (t ≤ asof − 2)."""
        d = self.panel.dates
        pos = d.searchsorted(pd.Timestamp(asof), side="right") - 1
        return d[pos - 2] if pos >= 2 else None

    def risk_model(self, asof) -> RiskModel:
        if self.f is None:
            self.fit(end=asof)  # leaklint: allow QL004 lazy fit; risk_model uses dates <= asof-2
        last = self.usable_until(asof)
        f = self.f.loc[:last] if last is not None else self.f.iloc[:0]
        if len(f) < self.cfg.min_history:
            raise ValueError(f"only {len(f)} factor-return observations before {pd.Timestamp(asof).date()}")
        B = self.exposures(asof)
        f = f.reindex(columns=B.columns).fillna(0.0)
        F = factor_covariance(f, self.cfg.hl_vol, self.cfg.hl_corr, self.cfg.nw_lags)
        size = self.styles_.get("size")
        D = specific_variance(self.eps.loc[:last].reindex(columns=B.index), size.loc[asof] if size is not None else None,
                              self.cfg.hl_spec, self.cfg.spec_shrink, nw_lags=self.cfg.nw_lags)
        return RiskModel(B=B, F=F, D=D, asof=pd.Timestamp(asof))
