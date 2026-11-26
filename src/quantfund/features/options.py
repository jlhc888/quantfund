"""Option-implied features (SPEC-14 §14.4): forward variance risk premium.

VRP_t = IV²_t(30d) − E_t[RV²(next 30d)], with the realised-variance forecast from a POOLED ridge HAR model
(daily, weekly and monthly realised variance as regressors, all names stacked) fitted walk-forward: the model
used at date t was trained only on samples whose 21-day target window had fully ended by t. Causal by
construction (FEAT-CAUSAL): recomputing on data truncated at t reproduces every value ≤ t.

Mechanism: investors pay a premium to insure against variance; a high VRP is compensation for bearing crash
risk. Win rate is never evidence — short-vol P&L is negatively skewed (SPEC-11 §11.9).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ANN = 252


def har_features(returns: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r2 = returns.pow(2) * ANN
    return {"rv_d": r2, "rv_w": r2.rolling(5, min_periods=5).mean(), "rv_m": r2.rolling(22, min_periods=22).mean()}


def har_rv_forecast(returns: pd.DataFrame, horizon: int = 21, train_min: int = 504, refit_every: int = 63,
                    alpha: float = 1.0) -> pd.DataFrame:
    """date × symbol forecast of annualised realised variance over the next ``horizon`` days."""
    feats = har_features(returns)
    target = (returns.pow(2) * ANN).rolling(horizon, min_periods=horizon).mean().shift(-horizon)  # leaklint: allow QL001 label; used only for samples <= refit - horizon
    dates = returns.index
    out = pd.DataFrame(np.nan, index=dates, columns=returns.columns)
    X_all = np.stack([np.log(feats[k].clip(lower=1e-8)).to_numpy() for k in ("rv_d", "rv_w", "rv_m")], axis=-1)
    y_all = np.log(target.clip(lower=1e-8)).to_numpy()
    refits = list(range(train_min, len(dates), refit_every))
    for n, i in enumerate(refits):
        last_train = i - horizon  # sample s is usable at i only if its target window (s+1 .. s+h) ended by i
        X = X_all[: last_train + 1].reshape(-1, 3)
        y = y_all[: last_train + 1].reshape(-1)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        if ok.sum() < 100:
            continue
        m = Ridge(alpha=alpha).fit(X[ok], y[ok])  # leaklint: allow QL004 walk-forward, purged by horizon
        j = refits[n + 1] if n + 1 < len(refits) else len(dates)
        Xp = X_all[i:j]
        shp = Xp.shape[:2]
        flat = Xp.reshape(-1, 3)
        pred = np.full(flat.shape[0], np.nan)
        good = np.isfinite(flat).all(axis=1)
        pred[good] = np.exp(m.predict(flat[good]))
        out.iloc[i:j] = pred.reshape(shp)
    return out


def vrp_feature(iv30: pd.DataFrame, returns: pd.DataFrame, **kw) -> pd.DataFrame:
    """IV²(30d) − E_t[RV²(30d)], annualised variance units. ``iv30`` is annualised implied vol (date × symbol)."""
    rv = har_rv_forecast(returns, **kw).reindex_like(iv30)
    return iv30.pow(2) - rv
