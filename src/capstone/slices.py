"""Error analysis by subgroup, on the out-of-fold dev predictions (never the test block).

Three slice families: plan, a derived tenure bucket, and club. Each slice reports its
count, lapse rate, coverage, recall, false alarms, net SAR value and average precision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from capstone.threshold import row_value

TENURE_BINS = [-np.inf, 6, 24, np.inf]
TENURE_LABELS = ["new (<6mo)", "established (6-23mo)", "veteran (24+mo)"]
SLICE_COLS = ["plan", "tenure_bucket", "club"]


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tenure_bucket"] = pd.cut(df["tenure_months"], bins=TENURE_BINS, labels=TENURE_LABELS, right=False)
    return df


def _slice_row(name: str, y: np.ndarray, p: np.ndarray, called: np.ndarray) -> dict:
    has_both = 0 < y.sum() < len(y)
    return {
        "slice": name,
        "n": len(y),
        "rate": round(float(y.mean()), 6),
        "coverage": round(float(called.mean()), 6),
        "recall": round(float(y[called].sum() / y.sum()), 6) if y.sum() else np.nan,
        "false_alarms": int((called & (y == 0)).sum()),
        "net_value_sar": float(row_value(y)[called].sum()),
        "average_precision": round(float(average_precision_score(y, p)), 6) if has_both else np.nan,
    }


def full_slice_report(oof: pd.DataFrame, called: np.ndarray) -> pd.DataFrame:
    """One row overall, then one row per slice value, for an explicit set of calls."""
    oof = add_tenure_bucket(oof).assign(_called=np.asarray(called, dtype=bool))
    rows = [_slice_row("overall", oof["y_true"].to_numpy(), oof["proba"].to_numpy(), oof["_called"].to_numpy())]
    for col in SLICE_COLS:
        for value, g in oof.groupby(col, observed=True):
            rows.append(
                _slice_row(f"{col}={value}", g["y_true"].to_numpy(), g["proba"].to_numpy(), g["_called"].to_numpy())
            )
    return pd.DataFrame(rows)


def per_plan_capacity_calls(oof: pd.DataFrame, capacity: float) -> np.ndarray:
    """Tested change: call the top `capacity` share within each plan separately, instead
    of the top share overall. Same total coverage, different allocation."""
    plan_cut = oof.groupby("plan")["proba"].transform(lambda s: s.quantile(1 - capacity))
    return (oof["proba"] >= plan_cut).to_numpy()


def compare_policies(oof: pd.DataFrame, policies: dict[str, np.ndarray]) -> pd.DataFrame:
    """Every slice under every policy, side by side, so the effect of a change on each
    slice (not only the one it targets) is visible."""
    tables = [full_slice_report(oof, called).assign(policy=name) for name, called in policies.items()]
    long = pd.concat(tables, ignore_index=True)
    wide = long.pivot(index="slice", columns="policy", values=["coverage", "recall", "false_alarms", "net_value_sar"])
    wide.columns = [f"{metric} | {policy}" for metric, policy in wide.columns]
    order = full_slice_report(oof, next(iter(policies.values())))["slice"]
    return wide.loc[order].reset_index()
