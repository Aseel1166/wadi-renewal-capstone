"""Error analysis by subgroup, on the out-of-fold dev predictions (never the test block).

Three slices: plan, a derived tenure bucket, and club.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

TENURE_BINS = [-np.inf, 6, 24, np.inf]
TENURE_LABELS = ["new (<6mo)", "established (6-24mo)", "veteran (>24mo)"]


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tenure_bucket"] = pd.cut(df["tenure_months"], bins=TENURE_BINS, labels=TENURE_LABELS)
    return df


def slice_table(oof: pd.DataFrame, slice_col: str, threshold: float) -> pd.DataFrame:
    rows = []
    for value, group in oof.groupby(slice_col, observed=True):
        y = group["y_true"].to_numpy()
        p = group["proba"].to_numpy()
        called = p >= threshold
        recall = float(y[called].sum() / y.sum()) if y.sum() else np.nan
        false_alarms = int(((called) & (y == 0)).sum())
        ap = average_precision_score(y, p) if y.sum() and y.sum() < len(y) else np.nan
        rows.append(
            {
                "slice": f"{slice_col}={value}",
                "n": len(group),
                "rate": round(float(y.mean()), 3),
                "recall": round(recall, 3) if recall == recall else np.nan,
                "false_alarms": false_alarms,
                "average_precision": round(ap, 3) if ap == ap else np.nan,
            }
        )
    return pd.DataFrame(rows)


def full_slice_report(oof: pd.DataFrame, threshold: float) -> pd.DataFrame:
    oof = add_tenure_bucket(oof)
    tables = [
        slice_table(oof, "plan", threshold),
        slice_table(oof, "tenure_bucket", threshold),
        slice_table(oof, "club", threshold),
    ]
    return pd.concat(tables, ignore_index=True)
