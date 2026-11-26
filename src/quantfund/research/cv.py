"""Purged walk-forward and purged k-fold cross-validation (SPEC-03 §03.2; ML4T ch6-7, Hands-On ch10).

Why purge?  A label at t looks h sessions forward, so the last h training labels overlap the test period.
Training on them leaks test-period returns. We drop every training index whose label window reaches into
the test fold: ``train < test_start - label_horizon``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardConfig:
    train_min: int = 504
    test_size: int = 126
    label_horizon: int = 1
    embargo: int = 0
    expanding: bool = True
    step: int | None = None


class PurgedWalkForward:
    def __init__(self, config: WalkForwardConfig):
        self.cfg = config

    def split(self, dates: pd.DatetimeIndex | int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = dates if isinstance(dates, int) else len(dates)
        c = self.cfg
        step = c.step or c.test_size
        test_start = c.train_min + c.label_horizon
        while test_start < n:
            test_end = min(test_start + c.test_size, n)
            train_end = test_start - c.label_horizon  # exclusive
            train_start = 0 if c.expanding else max(0, train_end - c.train_min)
            yield np.arange(train_start, train_end), np.arange(test_start, test_end)
            test_start += step

    def n_splits(self, n: int) -> int:
        return sum(1 for _ in self.split(n))


class PurgedKFold:
    """K contiguous test blocks; purge h before each block and embargo after it (combinatorial use)."""

    def __init__(self, n_splits: int = 5, label_horizon: int = 1, embargo: int = 0):
        self.k, self.h, self.e = n_splits, label_horizon, embargo

    def split(self, n: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        bounds = np.linspace(0, n, self.k + 1, dtype=int)
        idx = np.arange(n)
        for a, b in zip(bounds[:-1], bounds[1:]):
            test = idx[a:b]
            mask = (idx < a - self.h) | (idx >= b + self.e)
            yield idx[mask], test
