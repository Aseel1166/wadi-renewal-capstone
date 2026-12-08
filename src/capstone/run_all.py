"""Run every stage end-to-end and write the tables/figures that README.md quotes.

    uv run python -m capstone.run_all

Reproducible: fixed seed (capstone.data.SEED == 201) everywhere a model or a bootstrap
draws randomness.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from capstone import baselines, compare, cv, leakage_audit, slices, threshold
from capstone.data import TARGET_COL, load, dev_test_split
from capstone.models import make_hgb_pipeline, make_linear_pipeline

ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = ROOT / "reports" / "tables"


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df, info = load()
    dev, test = dev_test_split(df)

    print(f"dev rows: {len(dev)}  test rows: {len(test)}")
    print(f"dev lapse rate: {dev[TARGET_COL].mean():.3f}  test lapse rate: {test[TARGET_COL].mean():.3f}")

    # --- 4. Leakage audit ---
    exit_survey_crosstab = leakage_audit.detect_exit_survey_score(df)
    member_rate_nunique = leakage_audit.detect_member_lapse_rate(df)
    leak_scores = leakage_audit.before_after_scores(dev)
    exit_survey_crosstab.to_csv(TABLES_DIR / "leakage_exit_survey_crosstab.csv")
    member_rate_nunique.to_csv(TABLES_DIR / "leakage_member_rate_nunique.csv")
    leak_scores.to_csv(TABLES_DIR / "leakage_before_after.csv", index=False)
    print("\n[leakage audit]"); print(leak_scores.to_string(index=False))

    # --- 5. Model comparison (chronological CV, 5 folds) ---
    cv_results = cv.run_cv(dev)
    cv_summary = cv.summarize(cv_results)
    cv_results.to_csv(TABLES_DIR / "cv_results_by_fold.csv", index=False)
    cv_summary.to_csv(TABLES_DIR / "cv_summary.csv")
    print("\n[cross-validated comparison]"); print(cv_summary.to_string())

    # --- 6. Threshold from costs, using out-of-fold dev probabilities ---
    oof = threshold.out_of_fold_predictions(dev)
    thr_info = threshold.choose_threshold(oof["proba"].to_numpy())
    dev_policy = threshold.evaluate_policy(oof["y_true"].to_numpy(), oof["proba"].to_numpy(), thr_info["chosen_threshold"])
    threshold.save_pr_and_calibration_plots(oof["y_true"].to_numpy(), oof["proba"].to_numpy(), thr_info["chosen_threshold"])

    final_linear = clone(make_linear_pipeline())
    final_linear.fit(dev, dev[TARGET_COL])
    test_proba_linear = final_linear.predict_proba(test)[:, 1]
    test_policy = threshold.evaluate_policy(test[TARGET_COL].to_numpy(), test_proba_linear, thr_info["chosen_threshold"])

    rule_predict = baselines.fit_rule(dev, dev[TARGET_COL])
    rule_scores_test = rule_predict(test)
    rule_called_test = rule_scores_test >= 1
    rule_values_test = threshold.row_value(test[TARGET_COL].to_numpy())
    rule_policy_test = {
        "coverage": float(rule_called_test.mean()),
        "n_called": int(rule_called_test.sum()),
        "net_value_sar": float(rule_values_test[rule_called_test].sum()),
        "recall_of_lapsers": float(
            test[TARGET_COL].to_numpy()[rule_called_test].sum() / test[TARGET_COL].sum()
        ),
        "false_alarms": int(((rule_called_test) & (test[TARGET_COL].to_numpy() == 0)).sum()),
    }

    threshold_summary = {**thr_info, "dev_oof_policy": dev_policy, "test_policy": test_policy, "test_rule_policy": rule_policy_test}
    (TABLES_DIR / "threshold_summary.json").write_text(json.dumps(threshold_summary, indent=2))
    print("\n[threshold]"); print(json.dumps(threshold_summary, indent=2))

    # --- 7. Error analysis by slice + one tested change ---
    slice_report = slices.full_slice_report(oof, thr_info["chosen_threshold"])
    slice_report.to_csv(TABLES_DIR / "slice_report.csv", index=False)
    print("\n[slice report]"); print(slice_report.sort_values("average_precision").to_string(index=False))

    oof_perplan = oof.copy()
    oof_perplan["called_global"] = oof_perplan["proba"] >= thr_info["chosen_threshold"]
    oof_perplan["plan_threshold"] = oof_perplan.groupby("plan")["proba"].transform(lambda s: s.quantile(0.80))
    oof_perplan["called_perplan"] = oof_perplan["proba"] >= oof_perplan["plan_threshold"]

    def _policy_rows(called_col: str) -> list[dict]:
        y = oof_perplan["y_true"].to_numpy()
        values = threshold.row_value(y)
        called = oof_perplan[called_col].to_numpy()
        out = [
            {
                "slice": "overall",
                "n": len(oof_perplan),
                "coverage": round(float(called.mean()), 3),
                "net_value_sar": float(values[called].sum()),
                "recall": round(float(y[called].sum() / y.sum()), 3),
            }
        ]
        for plan, g in oof_perplan.groupby("plan"):
            c = g[called_col].to_numpy()
            yy = g["y_true"].to_numpy()
            group_values = values[g.index.to_numpy()]
            out.append(
                {
                    "slice": f"plan={plan}",
                    "n": len(g),
                    "coverage": round(float(c.mean()), 3),
                    "net_value_sar": float(group_values[c].sum()),
                    "recall": round(float(yy[c].sum() / yy.sum()), 3) if yy.sum() else None,
                }
            )
        return out

    policy_experiment = {
        "global_threshold": _policy_rows("called_global"),
        "per_plan_relative_threshold": _policy_rows("called_perplan"),
    }
    (TABLES_DIR / "weakest_slice_experiment.json").write_text(json.dumps(policy_experiment, indent=2))
    print("\n[weakest-slice experiment: global vs per-plan relative threshold]")
    print(json.dumps(policy_experiment, indent=2))

    # --- 8. Paired comparison with uncertainty (challenger vs baseline, held-out test) ---
    final_hgb = clone(make_hgb_pipeline())
    final_hgb.fit(dev, dev[TARGET_COL])
    test_proba_hgb = final_hgb.predict_proba(test)[:, 1]
    y_test = test[TARGET_COL].to_numpy()

    comparison = compare.paired_bootstrap_ap_difference(y_test, test_proba_hgb, test_proba_linear)
    comparison["test_ap_logistic_regression"] = float(average_precision_score(y_test, test_proba_linear))
    comparison["test_ap_gradient_boosted_trees"] = float(average_precision_score(y_test, test_proba_hgb))
    (TABLES_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2))
    print("\n[paired comparison, held-out test block]"); print(json.dumps(comparison, indent=2))

    print("\nDone. Tables in reports/tables/, figures in reports/figures/.")


if __name__ == "__main__":
    main()
