"""Split-aware preprocessing (SPEC-04 §04.1; ML4T ch7 SplitAwarePreprocessor, ch11; Hands-On ch11).

Fit on training rows only, then the *same object* transforms train, test and live data. Fitting a scaler on
the full sample is one of the four most common look-ahead bugs (Hands-On ch11).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class CrossSectionalPreprocessor:
    lower: float = 0.01
    upper: float = 0.99
    add_missing_indicators: bool = False
    params_: dict = field(default_factory=dict)

    def fit(self, X: pd.DataFrame) -> CrossSectionalPreprocessor:
        lo = X.quantile(self.lower)
        hi = X.quantile(self.upper)
        Xc = X.clip(lo, hi, axis=1)
        self.params_ = {"lo": lo, "hi": hi, "mean": Xc.mean(), "std": Xc.std().replace(0, 1.0)}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        p = self.params_
        Z = (X.clip(p["lo"], p["hi"], axis=1) - p["mean"]) / p["std"]
        if self.add_missing_indicators:
            for col in X.columns:
                Z[f"{col}_missing"] = X[col].isna().astype(float)
        return Z.fillna(0.0)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)
