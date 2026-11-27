"""Shared wiring used by BOTH the backtest CLI and the live runner (principle P1: one code path)."""

from __future__ import annotations

import pandas as pd

from quantfund.backtest import BacktestConfig, run_backtest
from quantfund.core.config import FundConfig
from quantfund.costs import CostModel
from quantfund.data import Panel, SyntheticConfig, generate_panel
from quantfund.data.adapters import CSVAdapter, YFinanceAdapter
from quantfund.portfolio import Compose, ConstructionConfig, DrawdownLadder, RiskAppetite, VolTarget, scores_to_weights
from quantfund.signals import get_strategy


def load_panel(cfg: FundConfig) -> Panel:
    d = cfg.data
    if d.source == "synthetic":
        panel = generate_panel(SyntheticConfig(n_assets=d.synthetic_assets, start=d.start, end=d.end,
                                               seed=d.synthetic_seed, benchmark_symbol=d.benchmark))
    elif d.source == "csv":
        panel = CSVAdapter(d.csv_dir).fetch(d.symbols, d.start, d.end)
    elif d.source in ("fmp", "equibles"):  # SPEC-18: provider prices; keys from .env
        from quantfund.data.adapters.base import run
        from quantfund.data.providers.equibles import EquiblesPriceFetcher
        from quantfund.data.providers.fmp import FMPPriceFetcher

        f = FMPPriceFetcher() if d.source == "fmp" else EquiblesPriceFetcher()
        panel = run(f, {"symbols": d.symbols, "start": d.start, "end": d.end})
    elif d.source == "csv_universe":
        from quantfund.data.adapters import CSVUniverseAdapter

        panel = CSVUniverseAdapter(d.csv_dir).fetch([], d.start, d.end)
    else:
        panel = YFinanceAdapter().fetch(d.symbols, d.start, d.end)
    if d.facts == "synthetic":
        from quantfund.data.synthetic_facts import attach_synthetic_facts

        attach_synthetic_facts(panel, d.synthetic_seed)
    elif d.facts == "store":
        panel.facts = load_facts(d.facts_store)
    return panel


def load_facts(store: str):
    """Latest stored versions of the SPEC-09 datasets (fundamentals: C5 FactTable; form4 / holdings13f: frames)."""
    from quantfund.data.facts import FactTable
    from quantfund.data.store import ParquetStore
    from quantfund.data.synthetic_facts import FactBundle

    st = ParquetStore(store)
    out = FactBundle()
    if st.versions("fundamentals"):
        out["fundamentals"] = FactTable.read(st, "fundamentals")
    for name in ("form4", "holdings13f", "congress", "short_interest", "fails_to_deliver", "beneficial_ownership"):
        if st.versions(name):
            out[name] = st.read(name)
    return out


def cost_model(cfg: FundConfig) -> CostModel:
    c = cfg.costs
    return CostModel(c.commission_bps, c.half_spread_bps, c.impact_eta)


def construction(cfg: FundConfig) -> ConstructionConfig:
    return ConstructionConfig(**cfg.construction.model_dump())


def overlay(cfg: FundConfig):
    o = cfg.overlay
    parts = []
    if o.risk_appetite:
        parts.append(RiskAppetite(dd_tol=o.dd_tol, min_risk=o.min_risk, max_risk=o.max_risk, shape=o.shape))
    if o.vol_target:
        parts.append(VolTarget(target=o.vol_target))
    if o.drawdown_ladder:
        parts.append(DrawdownLadder())
    return Compose(tuple(parts)) if parts else None


def compute_scores(panel: Panel, cfg: FundConfig) -> pd.DataFrame:
    params = {"benchmark": cfg.data.benchmark, **cfg.params}
    return get_strategy(cfg.strategy)(panel, params)


def risk_model_fn(panel: Panel, cfg: FundConfig):
    """SPEC-10 factor risk model as a callable t -> RiskModel (only when the config asks for it)."""
    if cfg.construction.cov_estimator != "factor":
        return None
    from quantfund.risk.factor_model import FactorModel, FactorModelConfig

    box: dict = {}

    def rm(t):  # lazy: fitted on the first rebalance that needs it (the live runner skips it on hold days)
        if "fm" not in box:
            box["fm"] = FactorModel(panel, getattr(panel, "reference", None), getattr(panel, "secmaster", None),  # leaklint: allow QL004 PIT via usable_until
                                    FactorModelConfig(min_sector_names=3, min_names=10)).fit()
        try:
            return box["fm"].risk_model(t)
        except ValueError:  # not enough factor history yet: fall back to the shrinkage estimator
            return None

    return rm


def compute_targets(panel: Panel, cfg: FundConfig, scores: pd.DataFrame | None = None,
                    only_dates=None, w_prev=None) -> pd.DataFrame:
    scores = compute_scores(panel, cfg) if scores is None else scores
    rets = panel.field("close", adjusted=True).pct_change()
    return scores_to_weights(scores, rets, construction(cfg), only_dates=only_dates,
                             risk_model=risk_model_fn(panel, cfg), w_prev=w_prev)


def backtest(panel: Panel, cfg: FundConfig, targets: pd.DataFrame | None = None, cost_multiplier: float = 1.0,
             use_overlay: bool = True):
    targets = compute_targets(panel, cfg) if targets is None else targets
    dl = getattr(panel, "delistings", None)
    dlr = dl["delist_return"].dropna().to_dict() if dl is not None and len(dl) else None
    bc = BacktestConfig(initial_capital=cfg.initial_capital, cost_model=cost_model(cfg).scaled(cost_multiplier),
                        delist_returns=dlr)
    return run_backtest(panel, targets, bc, overlay=overlay(cfg) if use_overlay else None)
