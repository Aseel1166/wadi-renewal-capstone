"""Interactive results dashboard: one self-contained HTML file, no server, no internet.

`capstone.run_all` writes it to <out-dir>/dashboard.html at the end of every run, from the
same objects it writes to tables/. The page embeds the out-of-fold dev predictions and the
test-block predictions, so capacity and threshold can be changed live in the browser and
every policy number is recomputed exactly as threshold.py computes it.

Open the committed dashboard without rerunning anything:

    uv run python -m capstone.dashboard
"""

from __future__ import annotations

import json
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss

from capstone import threshold
from capstone.baselines import RULE_VISITS_THRESHOLD
from capstone.data import TARGET_COL, TIME_COL
from capstone.slices import add_tenure_bucket

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("dashboard_template.html")
DEFAULT_PATH = ROOT / "reports" / "dashboard.html"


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
    oof_t = add_tenure_bucket(oof)
    test_t = add_tenure_bucket(test.rename(columns={TARGET_COL: "y_true"}).assign(proba=test_proba))
    frac_pos, mean_pred = calibration_curve(oof["y_true"], oof["proba"], n_bins=10, strategy="quantile")

    return {
        "settings": settings,
        "costs": {
            "call": threshold.CALL_COST,
            "save_rate": threshold.SAVE_RATE,
            "lapse": threshold.LAPSE_COST,
            "capacity": threshold.CAPACITY_FRACTION,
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
            "crosstab": {
                "zero_not_lapsed": int(exit_survey_crosstab.loc[0, 0]) if 0 in exit_survey_crosstab.index else 0,
                "zero_lapsed": int(exit_survey_crosstab.loc[0, 1]) if 0 in exit_survey_crosstab.index else 0,
                "nonzero_not_lapsed": int(exit_survey_crosstab.drop(index=0, errors="ignore")[0].sum()),
                "nonzero_lapsed": int(exit_survey_crosstab.drop(index=0, errors="ignore")[1].sum()),
            },
            "member_rate": _records(member_rate_vs_observed)[0],
            "scores": _records(leak_scores),
        },
        "cv": _records(
            cv_results[["candidate", "fold", "n_train", "n_val", "train_end", "val_start", "val_end",
                        "average_precision", "roc_auc"]].assign(
                train_end=lambda d: d["train_end"].astype(str).str[:10],
                val_start=lambda d: d["val_start"].astype(str).str[:10],
                val_end=lambda d: d["val_end"].astype(str).str[:10],
            )
        ),
        "threshold": thr_info,
        "calibration": {
            "mean_pred": [float(x) for x in mean_pred],
            "frac_pos": [float(x) for x in frac_pos],
            "brier": float(brier_score_loss(oof["y_true"], oof["proba"])),
            "mean_proba": float(oof["proba"].mean()),
            "observed": float(oof["y_true"].mean()),
        },
        "oof_ap": float(average_precision_score(oof["y_true"], oof["proba"])),
        "oof": _columns(
            oof_t.assign(tenure_bucket=oof_t["tenure_bucket"].astype(str)),
            ["fold", "y_true", "proba", "plan", "club", "tenure_bucket", "visits_last_30d"],
        ),
        "test": _columns(
            test_t.assign(tenure_bucket=test_t["tenure_bucket"].astype(str)),
            ["y_true", "proba", "plan", "club", "tenure_bucket", "visits_last_30d"],
        ),
        "supporting": {name: _records(table) for name, table in supporting.items()},
        "comparison": comparison,
    }


def write(payload: dict, path: Path) -> Path:
    html = TEMPLATE.read_text(encoding="utf-8")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html.replace("/*__PAYLOAD__*/null", data), encoding="utf-8")
    return path


def open_in_browser(path: Path = DEFAULT_PATH) -> None:
    if not path.exists():
        sys.exit(f"{path} not found. Run `uv run python -m capstone.run_all` first.")
    webbrowser.open(path.resolve().as_uri())
    print(f"Opened {path}")


if __name__ == "__main__":
    open_in_browser(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
