"""Strategy registry (SPEC-04 §04.4).

A strategy is a PURE function ``(panel, params) -> scores`` (contract C2). The backtest and the live runner
call the very same function (principle P1: one code path). Each docstring states the mechanism (E1).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from quantfund.data.panel import Panel
from quantfund.data.universe import liquid_universe
from quantfund.features import momentum as mom
from quantfund.features import regimes, relative, transforms, volatility
from quantfund.labels import forward_open_returns
from quantfund.models import GBMModel, RidgeModel, walk_forward_predict
from quantfund.research.cv import PurgedWalkForward, WalkForwardConfig

StrategyFn = Callable[[Panel, dict], pd.DataFrame]
REGISTRY: dict[str, StrategyFn] = {}


def register(name: str):
    def deco(fn: StrategyFn) -> StrategyFn:
        REGISTRY[name] = fn
        return fn

    return deco


def _universe(panel: Panel, p: dict) -> pd.DataFrame:
    bench = p.get("benchmark", "BENCH")
    return liquid_universe(panel, min_history=p.get("min_history", 252), min_adv=p.get("min_adv", 5e6),
                           min_price=p.get("min_price", 5.0), exclude=(bench,))


def _mask(scores: pd.DataFrame, elig: pd.DataFrame) -> pd.DataFrame:
    return scores.where(elig.reindex_like(scores).fillna(False).astype(bool))


@register("momentum_12_1")
def momentum_12_1(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism: risk compensation + slow information diffusion (time-series persistence of relative
    performance). Crash risk in sharp reversals is the price. Vol-scaled 12-1 momentum, cross-sectional rank."""
    px = panel.field("close", adjusted=True)
    s = mom.vol_scaled_momentum(px, p.get("lookback", 252), p.get("skip", 21))
    return _mask(transforms.cs_rank(s), _universe(panel, p))


@register("short_reversal")
def short_reversal(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism: liquidity provision — buying recent losers supplies liquidity to forced sellers.
    High turnover: must clear the 5 bp cost rule."""
    px = panel.field("close", adjusted=True)
    return _mask(transforms.cs_rank(mom.reversal_z(px, p.get("window", 21))), _universe(panel, p))


@register("low_vol")
def low_vol(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism: leverage-constrained investors overpay for high-beta/high-vol names (betting-against-beta)."""
    o = panel.ohlcv(adjusted=True)
    v = volatility.yang_zhang(o["open"], o["high"], o["low"], o["close"], p.get("window", 63))
    return _mask(transforms.cs_rank(-v), _universe(panel, p))


@register("regime_relative")
def regime_relative(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism (Bernut): relative trends persist as institutions rotate slowly; trade stocks whose
    benchmark-relative regime is bullish (long) / bearish (short)."""
    bench = p.get("benchmark", "BENCH")
    o = panel.ohlcv(adjusted=True)
    bc = o["close"][bench]
    rel = relative.relative_ohlc({k: v.drop(columns=[bench]) for k, v in o.items()}, bc)
    score = regimes.regime_score(rel)
    return _mask(score + 1e-6 * transforms.cs_rank(score.fillna(0)), _universe(panel, p))


def _ml_features(panel: Panel) -> dict[str, pd.DataFrame]:
    px = panel.field("close", adjusted=True)
    o = panel.ohlcv(adjusted=True)
    r = np.log(px / px.shift(1))
    feats = {
        "mom_21": mom.momentum(px, 21, 1),
        "mom_63": mom.momentum(px, 63, 1),
        "mom_126_21": mom.momentum(px, 126, 21),
        "mom_252_21": mom.momentum(px, 252, 21),
        "rev_5": mom.reversal_z(px, 5),
        "vol_21": r.rolling(21).std(),
        "pk_vol_63": volatility.parkinson(o["high"], o["low"], 63),
        "dist_high": mom.distance_to_high(px, 252),
    }
    return {k: transforms.cs_rank(v) for k, v in feats.items()}  # cross-sectional ranks: robust, stateless


@register("ml_ridge")
def ml_ridge(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism: a regularised linear combination of documented price anomalies (momentum, reversal, low
    vol). Predictions are strictly out-of-sample from purged walk-forward folds."""
    return _ml_strategy(panel, p, lambda: RidgeModel(purge=p.get("label_horizon", 21)))


@register("ml_gbm")
def ml_gbm(panel: Panel, p: dict) -> pd.DataFrame:
    """Same features as ml_ridge with gradient boosting; must beat ml_ridge in a knockout test to be used."""
    return _ml_strategy(panel, p, lambda: GBMModel())


def _ml_strategy(panel: Panel, p: dict, factory) -> pd.DataFrame:
    h = p.get("label_horizon", 21)
    elig = _universe(panel, p)
    feats = {k: v.drop(columns=[p.get("benchmark", "BENCH")], errors="ignore") for k, v in _ml_features(panel).items()}
    label = forward_open_returns(panel.field("open", adjusted=True), h).drop(columns=[p.get("benchmark", "BENCH")], errors="ignore")
    label = transforms.cs_rank(label) - 0.5  # cross-sectional target
    cv = PurgedWalkForward(WalkForwardConfig(train_min=p.get("train_min", 504), test_size=p.get("test_size", 126),
                                             label_horizon=h, expanding=True))
    pred = walk_forward_predict(feats, label, factory, cv, mask=elig.reindex_like(label))
    return _mask(pred, elig.reindex_like(pred))


@register("composite")
def composite(panel: Panel, p: dict) -> pd.DataFrame:
    """Equal-weight blend of component strategies' cross-sectional z-scores (ensembling, ML4T ch20)."""
    comps = p.get("components", ["momentum_12_1", "low_vol"])
    zs = [transforms.cs_zscore(REGISTRY[c](panel, p.get(c, {}) | {"benchmark": p.get("benchmark", "BENCH")})) for c in comps]
    out = sum(z.fillna(0) for z in zs) / len(zs)
    valid = sum(z.notna().astype(int) for z in zs) > 0
    return out.where(valid)


# ---------------------------------------------------------------- SPEC-09 §09.6-§09.8 signals (need panel.facts)
def _need_facts(panel: Panel, key: str):
    facts = getattr(panel, "facts", None)
    if facts is None or key not in facts:
        raise ValueError(f"strategy needs panel.facts[{key!r}] (set data.facts in the config)")


@register("gross_profitability")
def gross_profitability(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism (Novy-Marx 2013): gross profit is the cleanest accounting measure of economic productivity;
    profitable firms earn more than their valuation implies (risk or slow-moving expectations). Point-in-time:
    TTM from standalone quarters known at t, Q4 derived only when FY and 9M are both public."""
    from quantfund.features.fundamental import gross_profitability as gpa

    _need_facts(panel, "fundamentals")
    return _mask(transforms.cs_rank(gpa(panel)), _universe(panel, p))


@register("insider_net_buy")
def insider_net_buy(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism: open-market purchases (code P) are costly signals of private information. Score = rank of
    distinct buying insiders over 90 days + rank of purchase dollars / ADV. Awards, exercises, tax withholding and
    10b5-1 plan trades carry no signal and are excluded. Known from EDGAR acceptance, never the trade date."""
    from quantfund.features.fundamental import insider_features

    _need_facts(panel, "form4")
    buyers, dollars = insider_features(panel, p.get("window_days", 90))
    adv = (panel.field("close") * panel.field("volume")).rolling(63, min_periods=21).mean()
    score = transforms.cs_rank(buyers) + transforms.cs_rank(dollars / adv.reindex_like(dollars))
    return _mask(score, _universe(panel, p))


@register("ownership_breadth")
def ownership_breadth(panel: Panel, p: dict) -> pd.DataFrame:
    """Mechanism (Chen-Hong-Stein 2002): falling institutional breadth signals binding short-sale constraints
    (overpricing); rising breadth is bullish. Score = change in breadth over ``lag`` sessions, 13F books known
    from acceptance (≥ 45 days after the quarter they describe) — not copy-trading."""
    from quantfund.features.fundamental import ownership_features

    _need_facts(panel, "holdings13f")
    breadth, _ = ownership_features(panel)
    return _mask(transforms.cs_rank(breadth - breadth.shift(p.get("lag", 63))), _universe(panel, p))


@register("congress_net_buy")
def congress_net_buy(panel: Panel, p: dict) -> pd.DataFrame:
    """SPEC-17 §17.5. Hypothesis (contested in the literature): members of Congress trade on policy information.
    Score = rank of distinct members buying minus selling over ``window_days`` after DISCLOSURE (up to 45 days
    after the trade); tickers resolved point-in-time on the trade date; non-stock assets excluded."""
    from quantfund.features.congress import congress_activity

    _need_facts(panel, "congress")
    net, _ = congress_activity(panel, p.get("window_days", 30), p.get("weight", "count"))
    return _mask(transforms.cs_rank(net), _universe(panel, p))


def register_agent_strategy(spec, llm, cache, **kw) -> str:
    """Register an LLM agent variant as strategy ``agent:{id}@{prompt_version}:{model_id}`` (SPEC-13 §13.5)."""
    from quantfund.agents.strategy import make_agent_strategy

    REGISTRY[spec.strategy_name] = make_agent_strategy(spec, llm, cache, **kw)
    return spec.strategy_name


def get_strategy(name: str) -> StrategyFn:
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name]
