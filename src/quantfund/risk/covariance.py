"""Covariance estimators (SPEC-05 §05.1; ML4T ch14, ch17). Sample covariance is noisy when N ~ T;
shrinkage (Ledoit-Wolf) is the default for any optimiser."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def _psd(m: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    m = (m + m.T) / 2
    w, v = np.linalg.eigh(m)
    return (v * np.maximum(w, floor)) @ v.T


def _frame(m, cols):
    return pd.DataFrame(_psd(np.asarray(m)), index=cols, columns=cols)


def sample_cov(r: pd.DataFrame) -> pd.DataFrame:
    return _frame(r.dropna().cov().to_numpy(), r.columns)


def ewma_cov(r: pd.DataFrame, halflife: float = 60) -> pd.DataFrame:
    x = r.dropna()
    w = 0.5 ** (np.arange(len(x))[::-1] / halflife)
    w /= w.sum()
    xc = x - (w[:, None] * x.to_numpy()).sum(0)
    m = (xc.to_numpy() * w[:, None]).T @ xc.to_numpy()
    return _frame(m, r.columns)


def ledoit_wolf(r: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    x = r.dropna()
    lw = LedoitWolf().fit(x.to_numpy())
    return _frame(lw.covariance_, r.columns), float(lw.shrinkage_)
