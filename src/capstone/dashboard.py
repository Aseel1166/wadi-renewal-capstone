"""Data for the Streamlit results dashboard (src/capstone/app.py), and its launcher.

`capstone.run_all` writes <out-dir>/dashboard_data.json at the end of every run, from the
same objects it writes to tables/. It holds the result tables plus the out-of-fold dev
predictions and the test-block predictions, so the app can recompute every policy number
live (capacity / threshold sliders) with the project's own functions, without retraining.

Open the dashboard on the committed results:

    uv run python -m capstone.dashboard
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss

from capstone import threshold
from capstone.baselines import RULE_VISITS_THRESHOLD
from capstone.data import TARGET_COL, TIME_COL

ROOT = Path(__file__).resolve().parents[2]
APP = Path(__file__).with_name("app.py")
DATA_NAME = "dashboard_data.json"

PREDICTION_COLS = ["y_true", "proba", "plan", "club", "tenure_months", "visits_last_30d"]


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _columns(df: pd.DataFrame, cols: list[str]) -> dict:
    out = {}
    for c in cols:
        s = df[c]
        if s.dtype.kind == "f":
            out[c] = s.astype(float).tolist()
        elif s.dtype.kind in "iub":
            out[c] = s.astype(int).tolist()
        else:
            out[c] = s.astype(str).tolist()
    return out


def build_payload(
    *,
    settings: dict,
    df: pd.DataFrame,
    dev: pd.DataFrame,
    test: pd.DataFrame,
    exit_survey_crosstab: pd.DataFrame,
    member_rate_vs_observed: pd.DataFrame,
    leak_scores: pd.DataFrame,
    cv_results: pd.DataFrame,
    oof: pd.DataFrame,
    thr_info: dict,
    test_proba: np.ndarray,
    supporting: dict[str, pd.DataFrame],
    comparison: dict,
) -> dict:
    test_pred = test.rename(columns={TARGET_COL: "y_true"}).assign(proba=test_proba)
    frac_pos, mean_pred = calibration_curve(oof["y_true"], oof["proba"], n_bins=10, strategy="quantile")
    nonzero = exit_survey_crosstab.drop(index=0, errors="ignore")
    cv = cv_results[["candidate", "fold", "n_train", "n_val", "train_end", "val_start", "val_end",
                     "average_precision", "roc_auc"]].copy()
    for col in ["train_end", "val_start", "val_end"]:
        cv[col] = cv[col].astype(str).str[:10]

    return {
        "settings": settings,
        "costs": {
            "call": threshold.CALL_COST,
            "save_rate": threshold.SAVE_RATE,
            "lapse": threshold.LAPSE_COST,
            "breakeven": threshold.BREAKEVEN_PROBABILITY,
            "rule_visits": RULE_VISITS_THRESHOLD,
        },
        "data": {
            "rows": len(df),
            "members": int(df["member_id"].nunique()),
            "dev_rows": len(dev),
            "test_rows": len(test),
            "dev_start": str(dev[TIME_COL].min().date()),
            "dev_end": str(dev[TIME_COL].max().date()),
            "test_start": str(test[TIME_COL].min().date()),
            "test_end": str(test[TIME_COL].max().date()),
            "dev_rate": float(dev[TARGET_COL].mean()),
            "test_rate": float(test[TARGET_COL].mean()),
        },
        "leakage": {
            "exit_survey": {
                "zero_renewed": int(exit_survey_crosstab.loc[0, 0]) if 0 in exit_survey_crosstab.index else 0,
                "zero_lapsed": int(exit_survey_crosstab.loc[0, 1]) if 0 in exit_survey_crosstab.index else 0,
                "nonzero_renewed": int(nonzero[0].sum()),
                "nonzero_lapsed": int(nonzero[1].sum()),
            },
            "member_rate": _records(member_rate_vs_observed)[0],
            "scores": _records(leak_scores),
        },
        "cv": _records(cv),
        "threshold": thr_info,
        "calibration": {
            "mean_pred": [float(x) for x in mean_pred],
            "frac_pos": [float(x) for x in frac_pos],
            "brier": float(brier_score_loss(oof["y_true"], oof["proba"])),
            "mean_proba": float(oof["proba"].mean()),
            "observed": float(oof["y_true"].mean()),
        },
        "oof_ap": float(average_precision_score(oof["y_true"], oof["proba"])),
        "oof": _columns(oof, ["fold"] + PREDICTION_COLS),
        "test": _columns(test_pred, PREDICTION_COLS),
        "supporting": {name: _records(table) for name, table in supporting.items()},
        "comparison": comparison,
    }


def write(payload: dict, out_dir: Path) -> Path:
    path = out_dir / DATA_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return path


def launch(run_dir: Path | None = None) -> None:
    """Start the Streamlit app (blocks until it is stopped with Ctrl+C)."""
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP)]
    if run_dir is not None:
        cmd += ["--", "--run", str(run_dir)]
    subprocess.run(cmd, cwd=ROOT, check=False)


if __name__ == "__main__":
    launch(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
