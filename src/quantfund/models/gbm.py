"""Gradient boosting (SPEC-04 §04.2; ML4T ch12).

Recommended start: shallow trees + MAE loss + early stopping (+ monotone constraints where theory allows).
Uses sklearn HistGradientBoosting (same histogram algorithm family as LightGBM, no system deps);
set ``use_lightgbm=True`` with the ``ml`` extra installed.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


class GBMModel:
    def __init__(self, loss: str = "absolute_error", max_leaf_nodes: int = 15, learning_rate: float = 0.05,
                 max_iter: int = 300, l2_regularization: float = 1.0, min_samples_leaf: int = 200,
                 monotonic_cst=None, use_lightgbm: bool = False, random_state: int = 0):
        self.kw = dict(loss=loss, max_leaf_nodes=max_leaf_nodes, learning_rate=learning_rate, max_iter=max_iter,
                       l2_regularization=l2_regularization, min_samples_leaf=min_samples_leaf,
                       early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                       monotonic_cst=monotonic_cst, random_state=random_state)
        self.use_lightgbm = use_lightgbm
        self.model_ = None

    def fit(self, X, y, sample_weight=None, dates=None) -> GBMModel:
        if self.use_lightgbm:  # pragma: no cover - optional dependency
            import lightgbm as lgb

            self.model_ = lgb.LGBMRegressor(objective="l1", num_leaves=self.kw["max_leaf_nodes"],
                                            learning_rate=self.kw["learning_rate"], n_estimators=self.kw["max_iter"],
                                            reg_lambda=self.kw["l2_regularization"],
                                            min_child_samples=self.kw["min_samples_leaf"], verbose=-1)
            self.model_.fit(X, y, sample_weight=sample_weight)
        else:
            self.model_ = HistGradientBoostingRegressor(**self.kw).fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(X)
