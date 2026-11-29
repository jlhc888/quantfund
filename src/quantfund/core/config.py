"""Typed configuration (pydantic) loaded from YAML. The config hash is stamped on every decision."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_serializer

from quantfund.core.hashing import stable_hash
from quantfund.risk.limits import RiskLimits


class DataConfig(BaseModel):
    source: Literal["synthetic", "csv", "csv_universe", "yfinance", "fmp", "equibles"] = "synthetic"  # SPEC-17/18
    symbols: list[str] = []
    start: str = "2012-01-01"
    end: str = "2023-12-31"
    csv_dir: str | None = None
    synthetic_seed: int = 7
    synthetic_assets: int = 40
    benchmark: str = "BENCH"
    secondary_csv_dir: str | None = None  # second source for cross_source_check (SPEC-09 §09.9)
    canaries: dict[str, dict[str, tuple[float, float]]] = {}  # symbol -> field -> (lo, hi); live preflight
    facts: Literal["none", "synthetic", "store"] = "none"  # non-price datasets for SPEC-09 §09.6-§09.8 signals
    facts_store: str = "data_store"


class CostConfig(BaseModel):
    commission_bps: float = 1.0
    half_spread_bps: float = 2.0
    impact_eta: float = 0.2


class OverlayConfig(BaseModel):
    risk_appetite: bool = True
    dd_tol: float = -0.15
    min_risk: float = 0.25
    max_risk: float = 1.0
    shape: Literal["aggressive", "conservative", "linear"] = "conservative"
    vol_target: float | None = None
    drawdown_ladder: bool = True


class ConstructionModel(BaseModel):
    mode: Literal["long_only_topk", "long_short_quantile", "score_weighted"] = "long_short_quantile"
    top_k: int | None = None
    quantile: float = 0.2
    allocator: str = "inverse_vol"
    gross: float = 1.0
    rebalance: Literal["daily", "weekly", "monthly"] = "monthly"
    max_weight: float = 0.10
    net_min: float = -1.0
    net_max: float = 1.0
    cov_window: int = 126
    cov_estimator: Literal["sample", "ledoit_wolf", "factor"] = "ledoit_wolf"
    no_trade_band: float = 0.0  # SPEC-12 §12.7 (weight units)


class ResearchConfig(BaseModel):
    """SPEC-11: research runs see only the development window; the holdout is reserved for the lock."""

    dev_end: str | None = None  # last date research may look at (None = whole sample, exploratory)
    prereg: str | None = None  # path to a Prereg YAML; its hash is stamped on every trial
    lifecycle_dir: str = "research/lifecycle"


class GovernanceConfig(BaseModel):
    """SPEC-08 §08.4. LIVE always requires an approval; shadow/paper only if ``require_approval``."""

    require_approval: bool = False
    require_research_lock: bool = False  # live approval also needs research lock state HOLDOUT_PASSED


class RulesConfig(BaseModel):
    """SPEC-08 §08.5 event-driven risk rules (breach -> latched kill switch)."""

    enabled: bool = True
    dry_run: bool = False
    daily_loss: float = -0.03
    drawdown_flatten: float = -0.20
    reject_streak: int = 3
    slippage_z: float = 3.0
    slippage_n: int = 10


class VenueConfig(BaseModel):
    """A real broker for this strategy (SPEC-20). Credentials never live here: they come from the environment."""

    broker: Literal["ib", "alpaca", "moomoo"]
    mode: Literal["paper", "live"] = "paper"
    account: str = ""  # expected account id; empty = read QF_<BROKER>_ACCOUNT from the environment
    open_style: Literal["moo", "after_open"] = "moo"  # how a market order placed outside RTH executes (§20.5.3)
    allow_short: bool = False
    max_order_notional: float | None = None  # live-pilot cap (§20.5.5)
    host: str = "127.0.0.1"
    port: int | None = None  # IB: 4002 paper / 4001 live by default; moomoo OpenD: 11111
    client_id: int = 11  # IB API client id (one per process)
    security_firm: str = "FUTUMY"  # moomoo SecurityFirm


class ExecutionConfig(BaseModel):
    max_participation: float | None = 0.10  # share of trailing ADV a venue may fill per order day
    min_trade_notional: float = 100.0
    venue: VenueConfig | None = None  # None: the paper/shadow venue (the default for every existing config)

    @model_serializer(mode="wrap")
    def _drop_unset_venue(self, handler):
        """An unset venue is left out of every dump, so configs, trials, locks and approvals made before SPEC-20
        keep their hashes everywhere (not only in ``config_hash``)."""
        d = handler(self)
        if isinstance(d, dict) and d.get("venue") is None:
            d.pop("venue", None)
        return d


class FundConfig(BaseModel):
    name: str = "quantfund"
    version: str = "v1"
    strategy: str = "momentum_12_1"
    params: dict = Field(default_factory=dict)
    data: DataConfig = Field(default_factory=DataConfig)
    construction: ConstructionModel = Field(default_factory=ConstructionModel)
    costs: CostConfig = Field(default_factory=CostConfig)
    overlay: OverlayConfig = Field(default_factory=OverlayConfig)
    limits: RiskLimits = Field(default_factory=RiskLimits)
    initial_capital: float = 1_000_000.0
    state_dir: str = "state"
    ledger_path: str = "research/ledger.jsonl"
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    governance: GovernanceConfig = Field(default_factory=GovernanceConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @classmethod
    def load(cls, path: str | Path) -> FundConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()) or {})

    def config_hash(self) -> str:
        return stable_hash(self.model_dump())
