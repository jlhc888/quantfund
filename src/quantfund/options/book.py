"""Option book: aggregated Greeks in currency units, scenario grid, delta hedge (SPEC-07 §07.5; Options ch8, ch12)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from quantfund.options import bsm


@dataclass(frozen=True)
class OptionPosition:
    underlying: str
    kind: str  # "call" | "put"
    strike: float
    expiry_years: float
    qty: float  # contracts, signed
    multiplier: float = 100.0


@dataclass
class OptionBook:
    positions: list[OptionPosition] = field(default_factory=list)

    def add(self, p: OptionPosition) -> None:
        self.positions.append(p)

    def value(self, spot: float, vol: float, r: float, q: float = 0.0) -> float:
        return float(sum(bsm.price(spot, p.strike, p.expiry_years, r, vol, q, p.kind) * p.qty * p.multiplier
                         for p in self.positions))

    def greeks(self, spot: float, vol: float, r: float, q: float = 0.0) -> dict:
        tot = {"delta_shares": 0.0, "dollar_delta": 0.0, "gamma_1pct": 0.0, "vega_per_point": 0.0,
               "theta_per_day": 0.0}
        for p in self.positions:
            k = p.qty * p.multiplier
            d = bsm.delta(spot, p.strike, p.expiry_years, r, vol, q, p.kind)
            g = bsm.gamma(spot, p.strike, p.expiry_years, r, vol, q, p.kind)
            tot["delta_shares"] += d * k
            tot["dollar_delta"] += d * spot * k
            tot["gamma_1pct"] += 0.5 * g * (0.01 * spot) ** 2 * k  # P&L from gamma for a 1% move
            tot["vega_per_point"] += bsm.vega(spot, p.strike, p.expiry_years, r, vol, q, p.kind) / 100 * k
            tot["theta_per_day"] += bsm.theta(spot, p.strike, p.expiry_years, r, vol, q, p.kind) / 365 * k
        return {k: float(v) for k, v in tot.items()}

    def delta_hedge_shares(self, spot, vol, r, q=0.0) -> float:
        return -self.greeks(spot, vol, r, q)["delta_shares"]

    def scenario_grid(self, spot, vol, r, q=0.0, spot_shocks=(-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2),
                      vol_shocks=(-0.05, 0, 0.05, 0.10)) -> pd.DataFrame:
        base = self.value(spot, vol, r, q)
        grid = {dv: [self.value(spot * (1 + ds), max(vol + dv, 1e-4), r, q) - base for ds in spot_shocks]
                for dv in vol_shocks}
        return pd.DataFrame(grid, index=pd.Index(spot_shocks, name="spot_shock")).rename_axis(columns="vol_shock")
