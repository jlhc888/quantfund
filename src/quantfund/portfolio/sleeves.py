"""Allocation ACROSS strategy sleeves (SPEC-12 §12.3, §12.8; Bernut's risk-appetite "DEA" allocator, Kelly).

Each sleeve is a strategy from the registry with its own OOS return stream. Capital is split by risk budgets
(Euler contributions on the sleeves' covariance or tail measure), then:
  * a sleeve whose bootstrap Kelly fraction is ≤ 0 gets NO risk budget — f* ≤ 0 is a signal, not a rounding;
  * each sleeve's weight is multiplied by its own drawdown-based risk appetite (Bernut's failure-geometry cap:
    full risk at its equity peak, minimum risk at its drawdown tolerance).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.portfolio.optim import RM, AllocContext, risk_budget
from quantfund.portfolio.overlays import RiskAppetite
from quantfund.risk.covariance import ledoit_wolf


def bootstrap_kelly(r: pd.Series, n_boot: int = 500, block: int = 20, disaster_p: float = 0.0,
                    disaster_mult: float = 2.0, q: float = 0.10, fraction: float = 0.5, seed: int = 0) -> float:
    """Continuous Kelly f = μ/σ² on block-bootstrap resamples of the sleeve's OOS returns, with injected disasters
    (worst historical day × ``disaster_mult``, probability ``disaster_p`` per day). Returns the q-quantile across
    draws × ``fraction``, floored at 0. Common random numbers: the same resamples are used with and without
    disasters, so adding a disaster can never raise the result."""
    x = np.asarray(pd.Series(r).dropna(), float)
    n = len(x)
    if n < 2 * block:
        return 0.0
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    hits = np.random.default_rng(seed + 1).random((n_boot, n)) < disaster_p
    worst = x.min() * disaster_mult
    fs = np.empty(n_boot)
    for b in range(n_boot):
        s = np.concatenate([x[k: k + block] for k in starts[b]])[:n]
        s = np.where(hits[b], min(worst, s.min()) if disaster_p > 0 else s, s)
        v = s.var(ddof=1)
        fs[b] = s.mean() / v if v > 0 else 0.0
    return float(max(0.0, np.quantile(fs, q) * fraction))


def allocate_sleeves(returns: pd.DataFrame, budgets: pd.Series | None = None, rm: RM = "mv", alpha: float = 0.05,
                     kelly_gate: bool = True, appetite: RiskAppetite | None = RiskAppetite(), seed: int = 0,
                     disaster_p: float = 0.002) -> pd.DataFrame:
    """Sleeve weights (rows: weight, kelly, appetite, budget). Weights sum to ≤ 1 after appetite scaling."""
    R = returns.dropna(how="all").fillna(0.0)
    b = budgets.reindex(R.columns).fillna(0.0) if budgets is not None else pd.Series(1.0, index=R.columns)
    kelly = pd.Series({c: bootstrap_kelly(R[c], disaster_p=disaster_p, seed=seed) for c in R.columns})
    if kelly_gate:
        b = b.where(kelly > 0, 0.0)
    w = pd.Series(0.0, index=R.columns)
    live = b[b > 0].index
    if len(live) == 1:
        w[live] = 1.0
    elif len(live) > 1:
        ctx = AllocContext(cov=ledoit_wolf(R[live])[0], returns=R[live])
        w[live] = risk_budget(ctx, b[live], rm=rm, alpha=alpha)
    app = pd.Series({c: appetite((1 + R[c]).cumprod()) if appetite is not None else 1.0 for c in R.columns})
    return pd.DataFrame({"weight": w * app, "kelly": kelly, "appetite": app, "budget": b})
