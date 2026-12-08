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

from capstone.data import N_FOLDS, TARGET_COL, TIME_COL, chronological_folds
from capstone.models import make_linear_pipeline

CALL_COST = 25.0
SAVE_RATE = 0.25
LAPSE_COST = 600.0
CAPACITY_FRACTION = 0.20

BREAKEVEN_PROBABILITY = CALL_COST / (SAVE_RATE * LAPSE_COST)  # 0.1667

FIGURES_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"

# Columns carried alongside out-of-fold predictions, for slices and for scoring the card
# rule on exactly the same validation rows.
OOF_EXTRA_COLS = ["plan", "club", "tenure_months", "visits_last_30d", "visits_prev_30d"]


def row_value(y_true: np.ndarray) -> np.ndarray:
    """Expected net SAR value of calling a row with realised outcome y_true (0/1)."""
    return np.where(y_true == 1, SAVE_RATE * LAPSE_COST, 0.0) - CALL_COST


def out_of_fold_predictions(
    dev: pd.DataFrame, n_folds: int = N_FOLDS, make_pipeline=make_linear_pipeline
) -> pd.DataFrame:
    """Selected model (logistic regression; see reports/tables/cv_summary.csv) scored
    out-of-fold across the same chronological folds used for model comparison."""
    records = []
    for fold, (train_idx, val_idx) in enumerate(chronological_folds(dev, n_folds), start=1):
        train_df, val_df = dev.iloc[train_idx], dev.iloc[val_idx]
        pipe = clone(make_pipeline())
        pipe.fit(train_df, train_df[TARGET_COL])
        proba = pipe.predict_proba(val_df)[:, 1]
        record = pd.DataFrame(
            {
                "fold": fold,
                "period_end": val_df[TIME_COL].to_numpy(),
                "y_true": val_df[TARGET_COL].to_numpy(),
                "proba": proba,
            }
        )
        for col in OOF_EXTRA_COLS:
            record[col] = val_df[col].to_numpy()
        records.append(record)
    return pd.concat(records, ignore_index=True)


def capacity_threshold(proba: np.ndarray, capacity_fraction: float = CAPACITY_FRACTION) -> float:
    return float(np.quantile(proba, 1 - capacity_fraction))


def choose_threshold(
    proba: np.ndarray,
    capacity_fraction: float = CAPACITY_FRACTION,
    fixed_threshold: float | None = None,
) -> dict:
    """p* = max(break-even, capacity cut-off), unless a fixed threshold is forced (for
    example by an assessor's what-if: `run_all --threshold 0.3`)."""
    cap_thr = capacity_threshold(proba, capacity_fraction)
    chosen = max(BREAKEVEN_PROBABILITY, cap_thr) if fixed_threshold is None else fixed_threshold
    return {
        "breakeven_probability": BREAKEVEN_PROBABILITY,
        "capacity_fraction": capacity_fraction,
        "capacity_threshold": cap_thr,
        "fixed_threshold_override": fixed_threshold,
        "chosen_threshold": chosen,
    }


def evaluate_policy(y_true: np.ndarray, proba: np.ndarray, thr: float) -> dict:
    return evaluate_calls(y_true, proba >= thr)


def evaluate_calls(y_true: np.ndarray, called: np.ndarray) -> dict:
    """Coverage, recall, false alarms and net SAR value of an explicit set of calls."""
    called = np.asarray(called, dtype=bool)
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


def save_pr_and_calibration_plots(
    y_true: np.ndarray, proba: np.ndarray, thr: float, figures_dir: Path = FIGURES_DIR
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)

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
    fig.savefig(figures_dir / "precision_recall.png", dpi=150)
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
    fig.savefig(figures_dir / "calibration.png", dpi=150)
    plt.close(fig)


def validation_decision_table(oof: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Decision value of each policy on the same out-of-fold validation rows, per fold
    and in total: call nobody (no-action baseline), the card rule, and the model at p*."""
    from capstone.baselines import RULE_VISITS_THRESHOLD

    policies = {
        "call nobody (no-action baseline)": np.zeros(len(oof), dtype=bool),
        f"card rule (visits_last_30d <= {RULE_VISITS_THRESHOLD})": (oof["visits_last_30d"] <= RULE_VISITS_THRESHOLD).to_numpy(),
        "logistic regression at p*": (oof["proba"] >= thr).to_numpy(),
    }
    rows = []
    y = oof["y_true"].to_numpy()
    folds = oof["fold"].to_numpy()
    for name, called in policies.items():
        for fold in np.unique(folds):
            m = folds == fold
            rows.append({"policy": name, "fold": int(fold), "n": int(m.sum()), **evaluate_calls(y[m], called[m])})
        rows.append({"policy": name, "fold": "all", "n": len(y), **evaluate_calls(y, called)})
    return pd.DataFrame(rows)
