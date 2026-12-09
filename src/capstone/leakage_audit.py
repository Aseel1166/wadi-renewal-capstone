"""Reproduces how the two leaks were found, and measures the score before/after removing
each one, using the same chronological folds as the rest of the project.

Detection is run on the dev rows only, so the test block stays unopened until the final
evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from capstone.data import N_FOLDS, SEED, TARGET_COL, chronological_folds
from capstone.features import CATEGORICAL_COLS, NUMERIC_COLS, build_preprocessor


def detect_exit_survey_score(dev: pd.DataFrame) -> pd.DataFrame:
    """How it was found: cross-tabulate against the target."""
    return pd.crosstab(dev["exit_survey_score"], dev[TARGET_COL])


def detect_member_lapse_rate(dev: pd.DataFrame) -> pd.DataFrame:
    """How it was found: this field is constant per member across every period, which is
    only possible if it was computed from that member's whole history, future rows (and
    the outcome itself) included."""
    per_member_nunique = dev.groupby("member_id")["member_lapse_rate"].nunique()
    return per_member_nunique.value_counts().rename_axis("distinct_values_per_member").to_frame("members")


def member_lapse_rate_vs_observed(dev: pd.DataFrame) -> pd.DataFrame:
    """Second check: compare each member's member_lapse_rate with the share of that
    member's own dev rows that lapsed. An exact match means the field is literally the
    target averaged over the member's rows; a mismatch for the rest means it also averages
    rows after the dev period, i.e. future outcomes."""
    g = dev.groupby("member_id").agg(
        member_lapse_rate=("member_lapse_rate", "first"), observed_dev_lapse_rate=(TARGET_COL, "mean")
    )
    exact = (g["member_lapse_rate"] - g["observed_dev_lapse_rate"]).abs() < 0.0015
    return pd.DataFrame(
        [
            {
                "members": len(g),
                "correlation": round(float(g["member_lapse_rate"].corr(g["observed_dev_lapse_rate"])), 6),
                "share_exactly_equal": round(float(exact.mean()), 6),
            }
        ]
    )


def _cv_average_precision(
    dev: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str], n_folds: int = N_FOLDS
) -> dict:
    aps = []
    for train_idx, val_idx in chronological_folds(dev, n_folds):
        train_df, val_df = dev.iloc[train_idx], dev.iloc[val_idx]
        pipe = Pipeline(
            [
                ("preprocess", build_preprocessor(numeric_cols, categorical_cols)),
                ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
        pipe.fit(train_df, train_df[TARGET_COL])
        proba = pipe.predict_proba(val_df)[:, 1]
        aps.append(average_precision_score(val_df[TARGET_COL], proba))
    return {"mean_ap": round(float(np.mean(aps)), 6), "std_ap": round(float(np.std(aps, ddof=1)), 6)}


def before_after_scores(dev: pd.DataFrame, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Logistic regression average precision under each feature set."""
    versions = [
        ("exit_survey_score alone", ["exit_survey_score"], []),
        ("member_lapse_rate alone", ["member_lapse_rate"], []),
        ("final features + both leaks", NUMERIC_COLS + ["exit_survey_score", "member_lapse_rate"], CATEGORICAL_COLS),
        ("final features + exit_survey_score", NUMERIC_COLS + ["exit_survey_score"], CATEGORICAL_COLS),
        ("final features + member_lapse_rate", NUMERIC_COLS + ["member_lapse_rate"], CATEGORICAL_COLS),
        ("final features (both leaks removed)", NUMERIC_COLS, CATEGORICAL_COLS),
    ]
    rows = [
        {"version": name, **_cv_average_precision(dev, num, cat, n_folds)} for name, num, cat in versions
    ]
    return pd.DataFrame(rows)
