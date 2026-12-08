"""Load the Wadi renewals dataset and produce the single, shared dev/test split.

Every other module imports `load()` and `dev_test_split()` from here so that the same
rows end up in the same side of the split no matter which script calls it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

SEED = 201
DATASET_KEY = "wadi_renewals"

# Opened once: the last ~3 months are the final test block. Everything before it is the
# dev set used for baselines, the leakage audit, cross-validation and threshold selection.
# Both can be overridden from the command line (see capstone.run_all --help).
TEST_START = pd.Timestamp("2026-04-01")
N_FOLDS = 5

ENTITY_COL = "member_id"
TIME_COL = "period_end"
TARGET_COL = "lapsed"

# Identifiers: not predictive features.
ID_COLS = ["row_id", "member_id"]

# Confirmed by direct inspection of the dev rows (see capstone.leakage_audit and
# reports/tables/leakage_*.csv):
#   - exit_survey_score is 0 iff lapsed == 0 and non-zero iff lapsed == 1 (perfect separation);
#     it can only exist after a member has already left, so it is not known at the decision moment.
#   - member_lapse_rate is constant per member_id across every row regardless of date, i.e. it is
#     a lifetime aggregate computed using that member's future rows, including the outcome itself.
LEAKY_COLS = ["exit_survey_score", "member_lapse_rate"]

EXCLUDED_COLS = ID_COLS + LEAKY_COLS + [TIME_COL, TARGET_COL]


def load() -> tuple[pd.DataFrame, dict]:
    info = json.loads((DATA_DIR / "datasets.json").read_text(encoding="utf-8"))[DATASET_KEY]
    df = pd.read_csv(DATA_DIR / "raw" / info["file"], parse_dates=[info["time"]])
    # Stable sort with row_id as tie-breaker so the row order (and therefore every fold) is
    # identical on every machine.
    df = df.sort_values([info["time"], "row_id"], kind="mergesort").reset_index(drop=True)
    return df, info


def dev_test_split(
    df: pd.DataFrame, test_start: pd.Timestamp | str = TEST_START
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: dev = strictly before test_start, test = test_start onward.

    Opened once, never used to pick a model or a threshold.
    """
    test_start = pd.Timestamp(test_start)
    dev = df[df[TIME_COL] < test_start].reset_index(drop=True)
    test = df[df[TIME_COL] >= test_start].reset_index(drop=True)
    if dev.empty or test.empty:
        raise ValueError(f"test_start={test_start.date()} leaves an empty dev or test set")
    return dev, test


def chronological_folds(dev: pd.DataFrame, n_folds: int = N_FOLDS):
    """Expanding-window folds over *dates*, not rows.

    sklearn's TimeSeriesSplit is applied to the sorted unique period_end dates, then mapped
    back to rows, so every row of a given date falls on one side of a fold boundary only:
    each fold trains strictly on dates before the first date it validates on. Every module
    (CV comparison, leakage audit, out-of-fold threshold, experiments) uses this one
    function so they all see identical folds.
    """
    dates = np.sort(dev[TIME_COL].unique())
    for train_d, val_d in TimeSeriesSplit(n_splits=n_folds).split(dates):
        train_idx = np.flatnonzero(dev[TIME_COL].isin(dates[train_d]).to_numpy())
        val_idx = np.flatnonzero(dev[TIME_COL].isin(dates[val_d]).to_numpy())
        yield train_idx, val_idx


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED_COLS]
