"""Supporting experiments quoted in the README, all on dev rows and the shared
chronological folds (never the test block):

- rule_exploration: visit-count cut-offs for the card-rule baseline.
- visits_trend_experiment: first change tried on the weakest slice (an engineered
  visits trend feature).
- visits_correlation_by_plan: why the second change targeted the decision rule instead.
- hgb_configurations: gradient-boosted settings compared before fixing models.HGB_PARAMS.
- feature_ablation: does each personal / payment attribute earn its place? (data
  minimisation, requirement 9)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from capstone.data import N_FOLDS, TARGET_COL, chronological_folds
from capstone.features import CATEGORICAL_COLS, NUMERIC_COLS
from capstone.models import make_hgb_pipeline, make_linear_pipeline
from capstone.threshold import out_of_fold_predictions


def rule_exploration(dev: pd.DataFrame, max_visits: int = 8) -> pd.DataFrame:
    base = dev[TARGET_COL].mean()
    rows = []
    for cut in range(max_visits + 1):
        flagged = dev["visits_last_30d"] <= cut
        rate = dev.loc[flagged, TARGET_COL].mean()
        rows.append(
            {
                "rule": f"visits_last_30d <= {cut}",
                "share_flagged": round(float(flagged.mean()), 6),
                "lapse_rate_flagged": round(float(rate), 6),
                "lift_vs_base": round(float(rate / base), 6),
            }
        )
    return pd.DataFrame(rows)


def _cv_scores(dev: pd.DataFrame, make_pipeline, n_folds: int) -> dict:
    aps, aucs = [], []
    for train_idx, val_idx in chronological_folds(dev, n_folds):
        train_df, val_df = dev.iloc[train_idx], dev.iloc[val_idx]
        pipe = clone(make_pipeline())
        pipe.fit(train_df, train_df[TARGET_COL])
        proba = pipe.predict_proba(val_df)[:, 1]
        aps.append(average_precision_score(val_df[TARGET_COL], proba))
        aucs.append(roc_auc_score(val_df[TARGET_COL], proba))
    return {
        "mean_ap": round(float(np.mean(aps)), 6),
        "std_ap": round(float(np.std(aps, ddof=1)), 6),
        "mean_roc_auc": round(float(np.mean(aucs)), 6),
    }


def visits_trend_experiment(dev: pd.DataFrame, thr: float, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Adds visits_trend = visits_last_30d - visits_prev_30d to the linear model. Monthly
    recall is measured at the same operating threshold p* as the main analysis."""
    dev_t = dev.assign(visits_trend=dev["visits_last_30d"] - dev["visits_prev_30d"])
    rows = []
    for name, numeric in [("final features", NUMERIC_COLS), ("+ visits_trend", NUMERIC_COLS + ["visits_trend"])]:
        oof = out_of_fold_predictions(dev_t, n_folds, lambda numeric=numeric: make_linear_pipeline(numeric))
        monthly = oof[oof["plan"] == "monthly"]
        called = monthly["proba"] >= thr
        rows.append(
            {
                "feature_set": name,
                "oof_ap_overall": round(float(average_precision_score(oof["y_true"], oof["proba"])), 6),
                "monthly_recall_at_p*": round(float(monthly.loc[called, "y_true"].sum() / monthly["y_true"].sum()), 6),
            }
        )
    return pd.DataFrame(rows)


def visits_correlation_by_plan(dev: pd.DataFrame) -> pd.DataFrame:
    return (
        dev.groupby("plan")
        .apply(lambda g: pd.Series({"n": len(g), "lapse_rate": round(g[TARGET_COL].mean(), 6),
                                    "corr_visits_last_30d_vs_lapsed": round(g["visits_last_30d"].corr(g[TARGET_COL]), 6)}),
               include_groups=False)
        .reset_index()
    )


HGB_CANDIDATES = {
    "sklearn defaults": dict(learning_rate=0.1, max_leaf_nodes=31, max_iter=100, l2_regularization=0.0, min_samples_leaf=20),
    "shallower trees": dict(learning_rate=0.1, max_leaf_nodes=7, max_iter=100, l2_regularization=0.0, min_samples_leaf=20),
    "lower learning rate": dict(learning_rate=0.03, max_leaf_nodes=7, max_iter=300, l2_regularization=0.0, min_samples_leaf=20),
    "final (+ L2 and larger leaves)": dict(learning_rate=0.03, max_leaf_nodes=7, max_iter=300, l2_regularization=1.0, min_samples_leaf=50),
}


def hgb_configurations(dev: pd.DataFrame, n_folds: int = N_FOLDS) -> pd.DataFrame:
    rows = []
    for name, params in HGB_CANDIDATES.items():
        rows.append({"configuration": name, **params, **_cv_scores(dev, lambda p=params: make_hgb_pipeline(**p), n_folds)})
    rows.append({"configuration": "logistic regression (reference)", **_cv_scores(dev, make_linear_pipeline, n_folds)})
    return pd.DataFrame(rows)


ABLATION_COLS = ["age", "payment_method", "joined_channel"]


def feature_ablation(dev: pd.DataFrame, n_folds: int = N_FOLDS) -> pd.DataFrame:
    rows = [{"feature_set": "final features", **_cv_scores(dev, make_linear_pipeline, n_folds)}]
    for col in ABLATION_COLS:
        num = [c for c in NUMERIC_COLS if c != col]
        cat = [c for c in CATEGORICAL_COLS if c != col]
        rows.append({"feature_set": f"without {col}", **_cv_scores(dev, lambda n=num, c=cat: make_linear_pipeline(n, c), n_folds)})
    return pd.DataFrame(rows)
