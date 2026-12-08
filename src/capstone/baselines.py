"""Two baselines, scored with the same interface as the real models so cv.py can
compare all four on identical folds.

- Majority / no-action: scores every row with the training fold's positive rate. Ranking
  it is meaningless (every row ties), so its ranking score is just the base rate; its
  decision is "call nobody," the zero-action reference point for the cost comparison.
- Card rule, chosen from dev-set exploration (capstone.experiments.rule_exploration,
  written to reports/tables/rule_exploration.csv):
  flag a member if they visited the club 3 times or fewer in the last 30 days. That
  group is ~12% of dev rows and lapses at roughly twice the base rate.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

RULE_VISITS_THRESHOLD = 3


def fit_majority(train_df: pd.DataFrame, train_y: pd.Series) -> Callable[[pd.DataFrame], np.ndarray]:
    rate = float(train_y.mean())

    def predict(df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), rate)

    return predict


def fit_rule(train_df: pd.DataFrame, train_y: pd.Series) -> Callable[[pd.DataFrame], np.ndarray]:
    def predict(df: pd.DataFrame) -> np.ndarray:
        return (df["visits_last_30d"] <= RULE_VISITS_THRESHOLD).astype(float).to_numpy()

    return predict


BASELINE_BUILDERS = {
    "majority_no_action": fit_majority,
    "card_rule_low_visits": fit_rule,
}
