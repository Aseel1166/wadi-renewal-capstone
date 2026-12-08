"""Turn the stated decision costs into an operating threshold, using out-of-fold
probabilities from the dev set so the threshold is not chosen by peeking at the test block.

Costs are taken verbatim from data/datasets.json's `decision` field for wadi_renewals:
"A retention call with an offer costs SAR 25 and keeps a member who would have left one
time in four; a lapsed membership loses SAR 600. The team can call a fifth of expiring
memberships."
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit

from capstone.data import TARGET_COL, TIME_COL
from capstone.models import make_linear_pipeline

CALL_COST = 25.0
SAVE_RATE = 0.25
LAPSE_COST = 600.0
CAPACITY_FRACTION = 0.20

BREAKEVEN_PROBABILITY = CALL_COST / (SAVE_RATE * LAPSE_COST)  # 0.1667

FIGURES_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"


def row_value(y_true: np.ndarray) -> np.ndarray:
    """Expected net SAR value of calling a row with realised outcome y_true (0/1)."""
    return np.where(y_true == 1, SAVE_RATE * LAPSE_COST, 0.0) - CALL_COST


def out_of_fold_predictions(dev: pd.DataFrame, n_folds: int = 5) -> pd.DataFrame:
    """Selected model (logistic regression; see reports/tables/cv_summary.csv) scored
    out-of-fold across the same TimeSeriesSplit used for model comparison."""
    splitter = TimeSeriesSplit(n_splits=n_folds)
    records = []
    for train_idx, val_idx in splitter.split(dev):
        train_df, val_df = dev.iloc[train_idx], dev.iloc[val_idx]
        pipe = clone(make_linear_pipeline())
        pipe.fit(train_df, train_df[TARGET_COL])
        proba = pipe.predict_proba(val_df)[:, 1]
        records.append(
            pd.DataFrame(
                {
                    "period_end": val_df[TIME_COL].to_numpy(),
                    "y_true": val_df[TARGET_COL].to_numpy(),
                    "proba": proba,
                    "plan": val_df["plan"].to_numpy(),
                    "club": val_df["club"].to_numpy(),
                    "tenure_months": val_df["tenure_months"].to_numpy(),
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def capacity_threshold(proba: np.ndarray, capacity_fraction: float = CAPACITY_FRACTION) -> float:
    return float(np.quantile(proba, 1 - capacity_fraction))


def choose_threshold(proba: np.ndarray) -> dict:
    cap_thr = capacity_threshold(proba)
    chosen = max(BREAKEVEN_PROBABILITY, cap_thr)
    return {
        "breakeven_probability": BREAKEVEN_PROBABILITY,
        "capacity_threshold": cap_thr,
        "chosen_threshold": chosen,
    }


def evaluate_policy(y_true: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    called = proba >= thr
    values = row_value(y_true)
    coverage = float(called.mean())
    net_value = float(values[called].sum())
    recall = float(y_true[called].sum() / y_true.sum()) if y_true.sum() else 0.0
    false_alarms = int(((called) & (y_true == 0)).sum())
    return {
        "coverage": coverage,
        "n_called": int(called.sum()),
        "net_value_sar": net_value,
        "recall_of_lapsers": recall,
        "false_alarms": false_alarms,
    }


def save_pr_and_calibration_plots(y_true: np.ndarray, proba: np.ndarray, thr: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision)
    idx = int(np.searchsorted(thresholds, thr))
    idx = min(idx, len(precision) - 1)
    ax.scatter([recall[idx]], [precision[idx]], color="red", zorder=5, label=f"chosen threshold p*={thr:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall (out-of-fold, dev set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "precision_recall.png", dpi=150)
    plt.close(fig)

    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfectly calibrated")
    ax.plot(mean_pred, frac_pos, marker="o", label="logistic regression")
    ax.set_xlabel("Mean predicted probability (per bin)")
    ax.set_ylabel("Observed lapse rate (per bin)")
    ax.set_title("Calibration (out-of-fold, dev set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration.png", dpi=150)
    plt.close(fig)
