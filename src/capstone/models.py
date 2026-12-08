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


def make_linear_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor()),
            ("model", LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=SEED)),
        ]
    )


def _select_and_cast(df: pd.DataFrame) -> pd.DataFrame:
    X = feature_matrix(df).copy()
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")
    return X


def make_hgb_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("select_cast", FunctionTransformer(_select_and_cast)),
            (
                "model",
                HistGradientBoostingClassifier(
                    categorical_features="from_dtype",
                    learning_rate=0.03,
                    max_leaf_nodes=7,
                    max_iter=300,
                    l2_regularization=1.0,
                    min_samples_leaf=50,
                    random_state=SEED,
                ),
            ),
        ]
    )


MODEL_BUILDERS = {
    "logistic_regression": make_linear_pipeline,
    "gradient_boosted_trees": make_hgb_pipeline,
}
