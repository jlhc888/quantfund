"""Transaction-cost analysis (SPEC-08 §08.8; QuantDinger deviation report, StockSharp slippage rule).

Per fill, implementation shortfall vs the DECISION price (close t) splits into:
  gap_bps   = side · (open_{t+1} − close_t) / close_t     overnight move: alpha decay / timing, NOT cost
  exec_bps  = side · (fill − open_{t+1}) / close_t        execution slippage vs the open benchmark
  shortfall = gap + exec   (exactly)                      commission is reported separately
The cost model is an assumption until calibrated on our own fills: the impact coefficient η is re-estimated by
least squares of (exec + commission − fixed bps) on σ·sqrt(Q/ADV)·1e4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfund.core.calendar import next_session
from quantfund.costs.models import CostModel

COLUMNS = ["coid", "symbol", "side", "qty", "notional", "decision_date", "decision_px", "open_px", "fill_px",
           "gap_bps", "exec_bps", "shortfall_bps", "commission_bps", "total_bps", "model_bps", "excess_bps", "x_impact"]


def fill_tca(fills: list[dict], intents: dict[str, dict], opens: pd.DataFrame, cost_model: CostModel,
             adv_notional: pd.DataFrame | None = None, sigma: pd.DataFrame | None = None) -> pd.DataFrame:
    """``fills``: dicts with coid/symbol/qty/price/commission. ``intents``: coid -> {ref_price, as_of}."""
    rows = []
    for f in fills:
        it = intents.get(f["coid"])
        if it is None or not it.get("ref_price"):
            continue
        dec = float(it["ref_price"])
        d = pd.Timestamp(it["as_of"])
        ex = next_session(d)
        o = opens[f["symbol"]].get(ex, np.nan) if f["symbol"] in opens.columns else np.nan
        px = float(f["price"])
        open_px = float(o) if np.isfinite(o) else px  # immediate fills have no separate open benchmark
        side = float(np.sign(f["qty"]))
        notional = abs(f["qty"]) * px
        adv = float(adv_notional[f["symbol"]].get(d, np.nan)) if adv_notional is not None and f["symbol"] in adv_notional else np.nan
        sg = float(sigma[f["symbol"]].get(d, np.nan)) if sigma is not None and f["symbol"] in sigma else np.nan
        adv, sg = (adv if np.isfinite(adv) else 1e6), (sg if np.isfinite(sg) else 0.02)
        gap = side * (open_px - dec) / dec * 1e4
        exe = side * (px - open_px) / dec * 1e4
        comm = float(f["commission"]) / notional * 1e4 if notional else 0.0
        model = float(cost_model.cost_bps(notional, adv, sg))
        rows.append([f["coid"], f["symbol"], side, f["qty"], notional, d, dec, open_px, px, gap, exe, gap + exe, comm,
                     gap + exe + comm, model, exe + comm - model, sg * np.sqrt(notional / adv) * 1e4])
    return pd.DataFrame(rows, columns=COLUMNS)


def estimate_eta(tca: pd.DataFrame, fixed_bps: float) -> float:
    """Least squares through the origin of (exec + commission − fixed) on σ·sqrt(Q/ADV)·1e4."""
    x = tca["x_impact"].to_numpy(float)
    y = (tca["exec_bps"] + tca["commission_bps"] - fixed_bps).to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    return float((x[m] * y[m]).sum() / (x[m] ** 2).sum()) if (x[m] ** 2).sum() > 0 else float("nan")


def tca_summary(tca: pd.DataFrame, cost_model: CostModel, min_fills: int = 20) -> dict:
    if tca.empty:
        return {"n_fills": 0}
    realised = (tca["exec_bps"] + tca["commission_bps"]).mean()
    model = tca["model_bps"].mean()
    ratio = float(realised / model) if model else float("nan")
    fixed = cost_model.multiplier * (cost_model.commission_bps + cost_model.half_spread_bps)
    return {
        "n_fills": len(tca),
        "gap_bps_mean": float(tca["gap_bps"].mean()),
        "exec_bps_mean": float(tca["exec_bps"].mean()),
        "total_bps_p50": float(tca["total_bps"].median()),
        "total_bps_p90": float(tca["total_bps"].quantile(0.9)),
        "realised_model_ratio": ratio,
        "eta_hat": estimate_eta(tca, fixed),
        "eta_model": cost_model.impact_eta * cost_model.multiplier,
        "recalibrate": bool(len(tca) >= min_fills and not (0.67 <= ratio <= 1.5)),
    }


def tca_from_journal(events: list[dict], opens: pd.DataFrame, cost_model: CostModel,
                     adv_notional: pd.DataFrame | None = None, sigma: pd.DataFrame | None = None) -> pd.DataFrame:
    intents = {e["payload"]["coid"]: e["payload"] for e in events if e["event"] == "order_intent"}
    fills = [e["payload"] for e in events if e["event"] == "fill"]
    return fill_tca(fills, intents, opens, cost_model, adv_notional, sigma)
