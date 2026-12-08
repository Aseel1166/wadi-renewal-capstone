"""Preprocessing shared by every model: impute, encode, scale — fit on training rows only.

Column choice is scoped to `capstone.data.feature_cols`, which already drops identifiers,
the time column, the target and the two confirmed leakage columns.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = [
    "tenure_months",
    "visits_last_30d",
    "visits_prev_30d",
    "age",
    "price_sar",
    "complaints_90d",
]
CATEGORICAL_COLS = ["club", "plan", "joined_channel", "payment_method"]


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC_COLS), ("categorical", categorical, CATEGORICAL_COLS)]
    )


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[NUMERIC_COLS + CATEGORICAL_COLS]
