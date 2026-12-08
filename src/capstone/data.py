"""Load the Wadi renewals dataset and produce the single, shared dev/test split.

Every other module imports `load()` and `dev_test_split()` from here so that the same
rows end up in the same side of the split no matter which script calls it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

SEED = 201
DATASET_KEY = "wadi_renewals"

# Opened once: the last ~3 months are the final test block. Everything before it is the
# dev set used for baselines, the leakage audit, cross-validation and threshold selection.
TEST_START = pd.Timestamp("2026-04-01")

ENTITY_COL = "member_id"
TIME_COL = "period_end"
TARGET_COL = "lapsed"

# Identifiers: not predictive features.
ID_COLS = ["row_id", "member_id"]

# Confirmed by direct inspection of the raw data (see reports/tables/leakage_audit.csv):
#   - exit_survey_score is 0 iff lapsed == 0 and non-zero iff lapsed == 1 (perfect separation);
#     it can only exist after a member has already left, so it is not known at the decision moment.
#   - member_lapse_rate is constant per member_id across every row regardless of date, i.e. it is
#     a lifetime aggregate computed using that member's future rows, including the outcome itself.
LEAKY_COLS = ["exit_survey_score", "member_lapse_rate"]

EXCLUDED_COLS = ID_COLS + LEAKY_COLS + [TIME_COL, TARGET_COL]


def load() -> tuple[pd.DataFrame, dict]:
    info = json.loads((DATA_DIR / "datasets.json").read_text(encoding="utf-8"))[DATASET_KEY]
    df = pd.read_csv(DATA_DIR / "raw" / info["file"], parse_dates=[info["time"]])
    df = df.sort_values(info["time"]).reset_index(drop=True)
    return df, info


def dev_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: dev = strictly before TEST_START, test = TEST_START onward.

    Opened once, never used to pick a model or a threshold.
    """
    dev = df[df[TIME_COL] < TEST_START].reset_index(drop=True)
    test = df[df[TIME_COL] >= TEST_START].reset_index(drop=True)
    return dev, test


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in EXCLUDED_COLS]
