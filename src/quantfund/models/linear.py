"""Ridge baseline (SPEC-04 §04.2; ML4T ch11).

Every model must beat this. With low signal-to-noise (cross-sectional R² of 1-3%) shrinkage wins; sklearn
Ridge uses an *unnormalised* SSE so the useful alpha scales with n — search a wide grid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def mean_daily_ic(pred: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    df = pd.DataFrame({"p": pred, "y": y, "d": dates})
    ics = df.groupby("d").apply(lambda g: g["p"].rank().corr(g["y"].rank()) if len(g) > 4 else np.nan,
                                include_groups=False)
    return float(ics.mean())


class RidgeModel:
    def __init__(self, alphas=None, inner_val_frac: float = 0.2, purge: int = 1):
        self.alphas = np.logspace(-2, 8, 11) if alphas is None else np.asarray(alphas)
        self.inner_val_frac = inner_val_frac
        self.purge = purge
        self.alpha_: float | None = None
        self.model_: Ridge | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight=None, dates=None) -> RidgeModel:
        if dates is not None and len(self.alphas) > 1:
            ud = np.unique(dates)
            cut = int(len(ud) * (1 - self.inner_val_frac))
            tr = dates < ud[max(cut - self.purge, 1)]
            va = dates >= ud[cut]
            best, best_ic = self.alphas[0], -np.inf
            for a in self.alphas:
                m = Ridge(alpha=a).fit(X[tr], y[tr], sample_weight=None if sample_weight is None else sample_weight[tr])
                ic = mean_daily_ic(m.predict(X[va]), np.asarray(y[va]), dates[va])
                if np.isfinite(ic) and ic > best_ic:
                    best, best_ic = a, ic
            self.alpha_ = float(best)
        else:
            self.alpha_ = float(self.alphas[len(self.alphas) // 2])
        self.model_ = Ridge(alpha=self.alpha_).fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(X)

    @property
    def coef_(self):
        return self.model_.coef_
