"""Chronological cross-validation: compare baselines and models on identical folds.

Uses sklearn.model_selection.TimeSeriesSplit on the time-sorted dev set (expanding
window): fold k always trains on everything strictly before the rows it validates on,
mirroring how the model is actually used (predict the next period from history so far).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from capstone.baselines import BASELINE_BUILDERS
from capstone.data import TARGET_COL
from capstone.models import MODEL_BUILDERS

N_FOLDS = 5


def _sklearn_builder(make_pipeline) -> Callable:
    def fit(train_df: pd.DataFrame, train_y: pd.Series) -> Callable[[pd.DataFrame], np.ndarray]:
        pipe = clone(make_pipeline())
        pipe.fit(train_df, train_y)
        return lambda df: pipe.predict_proba(df)[:, 1]

    return fit


def all_candidates() -> dict[str, Callable]:
    candidates = dict(BASELINE_BUILDERS)
    for name, builder in MODEL_BUILDERS.items():
        candidates[name] = _sklearn_builder(builder)
    return candidates


def run_cv(dev: pd.DataFrame) -> pd.DataFrame:
    """Returns one row per (candidate, fold) with its validation-fold metrics."""
    splitter = TimeSeriesSplit(n_splits=N_FOLDS)
    candidates = all_candidates()
    rows = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(dev), start=1):
        train_df, val_df = dev.iloc[train_idx], dev.iloc[val_idx]
        train_y, val_y = train_df[TARGET_COL], val_df[TARGET_COL]
        for name, fit in candidates.items():
            predict = fit(train_df, train_y)
            scores = predict(val_df)
            rows.append(
                {
                    "candidate": name,
                    "fold": fold,
                    "n_train": len(train_df),
                    "n_val": len(val_df),
                    "val_start": val_df["period_end"].min(),
                    "val_end": val_df["period_end"].max(),
                    "average_precision": average_precision_score(val_y, scores),
                    "roc_auc": roc_auc_score(val_y, scores),
                }
            )
    return pd.DataFrame(rows)


def summarize(cv_results: pd.DataFrame) -> pd.DataFrame:
    return (
        cv_results.groupby("candidate")[["average_precision", "roc_auc"]]
        .agg(["mean", "std"])
        .round(4)
    )
