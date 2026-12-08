"""The two models under comparison, each as a fit-from-raw-dataframe pipeline.

- Regularised linear model: full impute/encode/scale preprocessing, then L2-penalised
  logistic regression.
- Gradient-boosted trees: sklearn's HistGradientBoostingClassifier using its native
  missing-value handling and native categorical support, so no imputation or one-hot
  encoding step is needed for it.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from capstone.data import SEED
from capstone.features import CATEGORICAL_COLS, build_preprocessor, feature_matrix


def make_linear_pipeline(
    numeric_cols: list[str] | None = None, categorical_cols: list[str] | None = None
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=SEED)),
        ]
    )


def _select_and_cast(df: pd.DataFrame) -> pd.DataFrame:
    X = feature_matrix(df).copy()
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")
    return X


# Final gradient-boosted configuration. capstone.experiments.hgb_configurations reruns the
# alternatives that were compared on the same CV folds before settling on this one.
HGB_PARAMS = dict(
    learning_rate=0.03,
    max_leaf_nodes=7,
    max_iter=300,
    l2_regularization=1.0,
    min_samples_leaf=50,
)


def make_hgb_pipeline(**overrides) -> Pipeline:
    params = {**HGB_PARAMS, **overrides}
    return Pipeline(
        [
            ("select_cast", FunctionTransformer(_select_and_cast)),
            (
                "model",
                HistGradientBoostingClassifier(
                    categorical_features="from_dtype", random_state=SEED, **params
                ),
            ),
        ]
    )


MODEL_BUILDERS = {
    "logistic_regression": make_linear_pipeline,
    "gradient_boosted_trees": make_hgb_pipeline,
}
