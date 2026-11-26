"""Walk-forward model pipeline (SPEC-04 §04.3; ML4T ch11-12, Hands-On ch14-15).

For each purged walk-forward fold: fit the preprocessor and model on TRAIN dates only, predict TEST dates.
Output holds out-of-sample predictions only — the only predictions a backtest may ever see.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from quantfund.models.preprocessing import CrossSectionalPreprocessor
from quantfund.research.cv import PurgedWalkForward


def stack_features(features: dict[str, pd.DataFrame], label: pd.DataFrame | None = None,
                   mask: pd.DataFrame | None = None) -> pd.DataFrame:
    cols = {k: v.stack(future_stack=True) for k, v in features.items()}
    df = pd.DataFrame(cols)
    if label is not None:
        df["__y"] = label.stack(future_stack=True).reindex(df.index)
    if mask is not None:
        m = mask.stack(future_stack=True).reindex(df.index).fillna(False).astype(bool)
        df = df[m]
    df.index.names = ["date", "symbol"]
    return df


def walk_forward_predict(
    features: dict[str, pd.DataFrame],
    label: pd.DataFrame,
    model_factory: Callable[[], object],
    cv: PurgedWalkForward,
    mask: pd.DataFrame | None = None,
    min_train_rows: int = 500,
    return_folds: bool = False,
):
    data = stack_features(features, label, mask)
    feats = [c for c in data.columns if c != "__y"]
    dates = pd.DatetimeIndex(sorted(data.index.get_level_values("date").unique()))
    d_level = data.index.get_level_values("date")
    preds = []
    folds = []
    for tr_idx, te_idx in cv.split(dates):
        tr_dates, te_dates = dates[tr_idx], dates[te_idx]
        tr = data[d_level.isin(tr_dates)].dropna(subset=["__y"])
        te = data[d_level.isin(te_dates)]
        tr = tr.dropna(subset=feats, how="all")
        if len(tr) < min_train_rows or len(te) == 0:
            continue
        pre = CrossSectionalPreprocessor().fit(tr[feats])
        Xtr = pre.transform(tr[feats])
        model = model_factory()
        model.fit(Xtr, tr["__y"].to_numpy(), dates=tr.index.get_level_values("date").to_numpy())
        p = pd.Series(model.predict(pre.transform(te[feats])), index=te.index)
        preds.append(p)
        folds.append({"train": (tr_dates[0], tr_dates[-1]), "test": (te_dates[0], te_dates[-1]), "model": model})
    if not preds:
        out = pd.DataFrame(np.nan, index=label.index, columns=label.columns)
    else:
        out = pd.concat(preds).unstack("symbol").reindex(index=label.index, columns=label.columns)
    return (out, folds) if return_folds else out
