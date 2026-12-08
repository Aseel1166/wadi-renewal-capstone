"""Reproduces how the two leaks were found, and measures the score before/after removing
each one, using the same chronological CV as the rest of the project.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from capstone.data import N_FOLDS, SEED, TARGET_COL, chronological_folds
from capstone.features import CATEGORICAL_COLS, NUMERIC_COLS, build_preprocessor


def detect_exit_survey_score(df: pd.DataFrame) -> pd.DataFrame:
    """How it was found: cross-tabulate against the target."""
    return pd.crosstab(df["exit_survey_score"], df[TARGET_COL])


def detect_member_lapse_rate(df: pd.DataFrame) -> pd.DataFrame:
    """How it was found: this field is constant per member across every period, which is
    only possible if it was computed from that member's whole history, future rows (and
    the outcome itself) included."""
    per_member_nunique = df.groupby("member_id")["member_lapse_rate"].nunique()
    return per_member_nunique.value_counts().to_frame("members")


def _cv_average_precision(dev: pd.DataFrame, extra_numeric_cols: list[str], n_folds: int = N_FOLDS) -> dict:
    numeric_cols = NUMERIC_COLS + extra_numeric_cols
    aps = []
    for train_idx, val_idx in chronological_folds(dev, n_folds):
        train_df, val_df = dev.iloc[train_idx], dev.iloc[val_idx]
        pre = build_preprocessor()
        pre.transformers[0] = ("numeric", pre.transformers[0][1], numeric_cols)
        pipe = Pipeline(
            [("preprocess", pre), ("model", LogisticRegression(max_iter=1000, random_state=SEED))]
        )
        pipe.fit(train_df, train_df[TARGET_COL])
        proba = pipe.predict_proba(val_df)[:, 1]
        aps.append(average_precision_score(val_df[TARGET_COL], proba))
    return {"mean_ap": float(np.mean(aps)), "std_ap": float(np.std(aps))}


def before_after_scores(dev: pd.DataFrame, n_folds: int = N_FOLDS) -> pd.DataFrame:
    rows = []
    rows.append({"version": "with both leaks", **_cv_average_precision(dev, ["exit_survey_score", "member_lapse_rate"], n_folds)})
    rows.append({"version": "with member_lapse_rate only", **_cv_average_precision(dev, ["member_lapse_rate"], n_folds)})
    rows.append({"version": "with exit_survey_score only", **_cv_average_precision(dev, ["exit_survey_score"], n_folds)})
    rows.append({"version": "leaks removed (final feature set)", **_cv_average_precision(dev, [], n_folds)})
    return pd.DataFrame(rows)
