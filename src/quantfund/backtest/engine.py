"""Event-driven daily backtest engine (SPEC-06 §06.1).

Timeline (non-negotiable — 01_first_principles §1):
  * targets.loc[t] is decided with information up to the close of t;
  * it is executed at the OPEN of t+1, at raw open prices, paying costs from the CostModel computed with
    trailing (<= t) ADV and volatility;
  * day t+1 P&L comes only from positions actually held: pre-trade holdings earn close_t -> open_{t+1},
    post-trade holdings earn open_{t+1} -> close_{t+1}.

This fixes the look-ahead in Bernut ch6's simulator (P&L after same-bar resize) and avoids the semantic
drift of vectorised engines (ML4T ch16: same-bar fills, ignoring cash, trading missing bars).

Positions are held in RAW shares. On a corporate action (change in adj_factor) shares are scaled by the
factor ratio, so splits are neutral and dividends (for vendor data with dividend-adjusted factors) are
treated as reinvested — the same convention as adjusted-price benchmarks.
"""

from __future__ import annotations

from collections.abc import Mapping

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from quantfund.costs.models import CostModel
from quantfund.data.panel import Panel


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 1_000_000.0
    cost_model: CostModel = field(default_factory=CostModel)
    fractional: bool = False
    lot: int = 1
    cash_rate: float = 0.0  # annual, on positive cash
    borrow_bps_annual: float = 25.0  # on short notional
    max_margin: float = 0.5  # cash may go to -max_margin * NAV (leverage on longs)
    adv_window: int = 21
    vol_window: int = 21
    delist_haircut: float = 0.0
    # SPEC-17 §17.1 (Shumway 1997): a vendor delisting return replaces the haircut for that symbol; dead firms
    # are sold at last close × (1 + delisting return), not at the last close
    delist_returns: Mapping[str, float] | None = None
    min_trade_notional: float = 0.0
    # SPEC-08 §08.6: fills capped at a share of trailing (<= t) ADV in shares; None = unlimited (legacy)
    max_participation: float | None = 0.10
    residual_policy: Literal["carry", "drop"] = "carry"
    # D7: a post-close order's SHARE COUNT is fixed at the decision close (live cannot see tomorrow's open).
    # "decision_close" sizes with close_t NAV and price (then applies any split ratio); "open" is the legacy
    # optimistic model that sizes with the execution-time open.
    sizing: Literal["decision_close", "open"] = "decision_close"


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    turnover: pd.Series
    positions: pd.DataFrame
    weights: pd.DataFrame
    trades: pd.DataFrame
    missed: pd.DataFrame
    gross_multiplier: pd.Series
    config: BacktestConfig
    unfilled: pd.DataFrame | None = None  # residual shares not filled because of the participation cap
    participation: pd.DataFrame | None = None  # |filled shares| / trailing ADV shares

    def summary(self, benchmark: pd.Series | None = None) -> dict:
        from quantfund.backtest.metrics import performance

        return performance(self.returns, benchmark=benchmark, turnover=self.turnover)


def run_backtest(
    panel: Panel,
    targets: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
    overlay: Callable[[pd.Series], float] | None = None,
) -> BacktestResult:
    dates = panel.dates
    syms = list(targets.columns)
    o = panel.field("open").reindex(index=dates, columns=syms)
    c = panel.field("close").reindex(index=dates, columns=syms)
    adj = panel.field("adj_factor").reindex(index=dates, columns=syms)
    vol_sh = panel.field("volume").reindex(index=dates, columns=syms)
    tgt = targets.reindex(index=dates, columns=syms)

    # trailing (<= t) liquidity and volatility, used for costs of trades executed at t+1
    adj_close = c * adj
    sigma = np.log(adj_close / adj_close.shift(1)).rolling(config.vol_window, min_periods=5).std()
    adv = (c * vol_sh).rolling(config.adv_window, min_periods=5).mean()
    adv_sh = vol_sh.rolling(config.adv_window, min_periods=1).mean()  # shares; known at close t

    O, A = o.to_numpy(float), adj.to_numpy(float)
    C_ff = c.ffill().to_numpy(float)
    SIG, ADV, TGT = sigma.to_numpy(float), adv.to_numpy(float), tgt.to_numpy(float)
    ADVSH = adv_sh.to_numpy(float)
    last_valid = np.array([c[s].last_valid_index() for s in syms], dtype=object)
    last_idx = np.array([dates.get_loc(d) if d is not None else -1 for d in last_valid])
    dlr = config.delist_returns or {}
    dl_mult = np.array([1.0 + dlr[s] if s in dlr and np.isfinite(dlr[s]) else 1.0 - config.delist_haircut
                        for s in syms])

    T, N = len(dates), len(syms)
    shares = np.zeros(N)
    cash = config.initial_capital
    eq = np.empty(T)
    costs_arr = np.zeros(T)
    turn = np.zeros(T)
    mult = np.full(T, np.nan)
    pos_hist = np.zeros((T, N))
    trades, missed = [], []
    cm = config.cost_model
    cap = config.max_participation
    carry_active = np.zeros(N, dtype=bool)
    carry_desired = np.zeros(N)
    unfilled_hist = np.zeros((T, N))
    part_hist = np.zeros((T, N))

    for k in range(T):
        if k > 0:
            # 1) corporate actions: keep economic exposure constant across adj_factor changes
            ratio = A[k] / A[k - 1]
            ok = np.isfinite(ratio) & (shares != 0)
            shares[ok] *= ratio[ok]
            # 2) delistings: liquidate at last close on the first day after the last bar
            dl = (last_idx == k - 1) & (shares != 0)
            if dl.any():
                proceeds = shares[dl] * C_ff[k - 1, dl] * dl_mult[dl]
                cash += proceeds.sum()
                for j in np.where(dl)[0]:
                    trades.append((dates[k], syms[j], -shares[j], C_ff[k - 1, j] * dl_mult[j], 0.0, "delist"))
                shares[dl] = 0.0
            # 3) execute yesterday's decision at today's open
            row = TGT[k - 1]
            new_target = bool(np.isfinite(row).any())
            if new_target or carry_active.any():
                px_open = np.where(np.isfinite(O[k]), O[k], np.nan)
                val_px = np.where(np.isfinite(px_open), px_open, C_ff[k - 1])
                nav_open = cash + np.nansum(shares * np.nan_to_num(val_px))
                tradable = np.isfinite(px_open) & (px_open > 0)
                if new_target:  # a new decision always overrides any carried residual
                    m = overlay(pd.Series(eq[:k], index=dates[:k])) if overlay is not None else 1.0
                    mult[k - 1] = m
                    w = np.nan_to_num(row) * m
                    if config.sizing == "decision_close":
                        px_dec = C_ff[k - 1]
                        ok_dec = np.isfinite(px_dec) & (px_dec > 0)
                        raw = np.where(ok_dec, w * eq[k - 1] / np.where(ok_dec, px_dec, 1.0), 0.0)
                        if not config.fractional:
                            raw = np.trunc(raw / config.lot) * config.lot
                        ratio_k = A[k] / A[k - 1]
                        ratio_k = np.where(np.isfinite(ratio_k), ratio_k, 1.0)
                        desired = np.where(tradable & ok_dec, raw * ratio_k, shares)
                    else:
                        desired = np.where(tradable, w * nav_open / np.where(tradable, px_open, 1.0), shares)
                        if not config.fractional:
                            desired = np.trunc(desired / config.lot) * config.lot
                    carry_desired = desired.copy()
                else:  # carry day: keep working towards the last decision's residual only
                    desired = np.where(carry_active, carry_desired, shares)
                delta = np.where(tradable, desired - shares, 0.0)
                if cap is not None:  # SPEC-08 §08.6: clip first, then cash, then lot rounding
                    limit = cap * np.nan_to_num(ADVSH[k - 1], nan=0.0)
                    clipped = np.clip(delta, -limit, limit)
                    if not config.fractional:
                        clipped = np.trunc(clipped / config.lot) * config.lot
                    residual = delta - clipped
                    if config.residual_policy == "drop":
                        for j in np.where(residual != 0)[0]:
                            missed.append((dates[k], syms[j], float(residual[j]), "participation_cap"))
                        carry_active[:] = False
                    else:
                        carry_active = (residual != 0) & tradable
                    unfilled_hist[k] = residual
                    delta = clipped
                else:
                    carry_active[:] = False
                notional = np.abs(delta) * np.nan_to_num(px_open)
                delta[notional < max(config.min_trade_notional, 1e-9)] = 0.0
                wants_trade = (np.abs(np.nan_to_num(row)) > 0) | (shares != 0)
                for j in np.where(~tradable & wants_trade & (last_idx >= k))[0]:
                    missed.append((dates[k], syms[j], float(np.nan_to_num(row[j])), "no_price"))
                # sells first, then buys scaled to respect the margin floor
                floor = -config.max_margin * nav_open
                sells = np.minimum(delta, 0.0)
                buys = np.maximum(delta, 0.0)
                px = np.nan_to_num(px_open)
                cost_s = cm.cost(sells * px, np.nan_to_num(ADV[k - 1], nan=1e6), SIG[k - 1])
                cash_after_sells = cash - (sells * px).sum() - cost_s.sum()
                buy_notional = (buys * px).sum()
                cost_b = cm.cost(buys * px, np.nan_to_num(ADV[k - 1], nan=1e6), SIG[k - 1])
                if cash_after_sells - buy_notional - cost_b.sum() < floor and buy_notional > 0:
                    scale = max(0.0, (cash_after_sells - floor) / (buy_notional + cost_b.sum()))
                    buys = np.trunc(buys * scale) if not config.fractional else buys * scale
                    cost_b = cm.cost(buys * px, np.nan_to_num(ADV[k - 1], nan=1e6), SIG[k - 1])
                delta = sells + buys
                tc = cost_s + cost_b
                cash = cash_after_sells - (buys * px).sum() - cost_b.sum()
                shares = shares + delta
                with np.errstate(divide="ignore", invalid="ignore"):
                    part_hist[k] = np.where(ADVSH[k - 1] > 0, np.abs(delta) / ADVSH[k - 1], 0.0)
                costs_arr[k] = tc.sum()
                turn[k] = 0.5 * (np.abs(delta) * px).sum() / nav_open if nav_open > 0 else 0.0
                for j in np.where(delta != 0)[0]:
                    trades.append((dates[k], syms[j], float(delta[j]), float(px[j]), float(tc[j]), "rebalance"))
        # 4) end of day: financing and valuation at the close (ffill through halts)
        short_val = -np.nansum(np.minimum(shares, 0) * np.nan_to_num(C_ff[k]))
        cash -= short_val * config.borrow_bps_annual / 1e4 / 252
        if cash > 0:
            cash += cash * config.cash_rate / 252
        eq[k] = cash + np.nansum(shares * np.nan_to_num(C_ff[k]))
        pos_hist[k] = shares

    equity = pd.Series(eq, index=dates, name="equity")
    rets = equity.pct_change().fillna(0.0).rename("returns")
    costs = pd.Series(costs_arr, index=dates, name="costs")
    gross = ((equity.diff() + costs) / equity.shift(1)).fillna(0.0).rename("gross_returns")
    positions = pd.DataFrame(pos_hist, index=dates, columns=syms)
    weights = positions.mul(c.ffill().fillna(0)).div(equity, axis=0)
    trades_df = pd.DataFrame(trades, columns=["date", "symbol", "qty", "price", "cost", "kind"])
    missed_df = pd.DataFrame(missed, columns=["date", "symbol", "target_weight", "reason"])
    return BacktestResult(
        equity=equity, returns=rets, gross_returns=gross, costs=costs,
        turnover=pd.Series(turn, index=dates, name="turnover"), positions=positions, weights=weights,
        trades=trades_df, missed=missed_df, gross_multiplier=pd.Series(mult, index=dates).dropna(), config=config,
        unfilled=pd.DataFrame(unfilled_hist, index=dates, columns=syms),
        participation=pd.DataFrame(np.nan_to_num(part_hist), index=dates, columns=syms),
    )
