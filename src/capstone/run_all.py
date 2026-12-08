"""Run every stage end-to-end and write the tables/figures that README.md quotes.

    uv run python -m capstone.run_all

What-if reruns (e.g. during the live defence) change the split, folds, capacity or
threshold from the command line and write to a separate folder, so the committed
results in reports/ stay untouched:

    uv run python -m capstone.run_all --test-start 2026-03-01 --out-dir runs/split_march
    uv run python -m capstone.run_all --capacity 0.30 --out-dir runs/capacity_30
    uv run python -m capstone.run_all --threshold 0.25 --out-dir runs/thr_025

Reproducible: fixed seed (capstone.data.SEED == 201) everywhere a model or a bootstrap
draws randomness.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from capstone import baselines, compare, cv, leakage_audit, slices, threshold
from capstone.data import N_FOLDS, TARGET_COL, TEST_START, dev_test_split, load
from capstone.models import make_hgb_pipeline, make_linear_pipeline

ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-start", default=str(TEST_START.date()),
                        help="first period_end date of the held-out test block (default: %(default)s)")
    parser.add_argument("--folds", type=int, default=N_FOLDS,
                        help="number of chronological CV folds (default: %(default)s)")
    parser.add_argument("--capacity", type=float, default=threshold.CAPACITY_FRACTION,
                        help="share of expiring memberships the team can call (default: %(default)s)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="force a fixed operating probability instead of max(break-even, capacity)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports",
                        help="where tables/ and figures/ are written (default: reports/)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    tables_dir = args.out_dir / "tables"
    figures_dir = args.out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df, info = load()
    dev, test = dev_test_split(df, args.test_start)

    settings = {"test_start": args.test_start, "folds": args.folds, "capacity": args.capacity,
                "fixed_threshold": args.threshold}
    print(f"settings: {settings}")
    (tables_dir / "run_settings.json").write_text(json.dumps(settings, indent=2))

    print(f"dev rows: {len(dev)}  test rows: {len(test)}")
    print(f"dev lapse rate: {dev[TARGET_COL].mean():.3f}  test lapse rate: {test[TARGET_COL].mean():.3f}")

    # --- 4. Leakage audit ---
    exit_survey_crosstab = leakage_audit.detect_exit_survey_score(dev)
    member_rate_nunique = leakage_audit.detect_member_lapse_rate(dev)
    member_rate_vs_observed = leakage_audit.member_lapse_rate_vs_observed(dev)
    leak_scores = leakage_audit.before_after_scores(dev, args.folds)
    exit_survey_crosstab.to_csv(tables_dir / "leakage_exit_survey_crosstab.csv")
    member_rate_nunique.to_csv(tables_dir / "leakage_member_rate_nunique.csv")
    member_rate_vs_observed.to_csv(tables_dir / "leakage_member_rate_vs_observed.csv", index=False)
    leak_scores.to_csv(tables_dir / "leakage_before_after.csv", index=False)
    print("\n[leakage detection, dev rows only]")
    print(exit_survey_crosstab.to_string()); print(member_rate_nunique.to_string())
    print(member_rate_vs_observed.to_string(index=False))
    print("\n[leakage audit: logistic regression AP, chronological CV]"); print(leak_scores.to_string(index=False))

    # --- 5. Model comparison (chronological CV) ---
    cv_results = cv.run_cv(dev, args.folds)
    cv_summary = cv.summarize(cv_results)
    cv_results.to_csv(tables_dir / "cv_results_by_fold.csv", index=False)
    cv_summary.to_csv(tables_dir / "cv_summary.csv")
    print("\n[cross-validated comparison]"); print(cv_summary.to_string())

    # --- 6. Threshold from costs, using out-of-fold dev probabilities ---
    oof = threshold.out_of_fold_predictions(dev, args.folds)
    thr_info = threshold.choose_threshold(oof["proba"].to_numpy(), args.capacity, args.threshold)
    dev_policy = threshold.evaluate_policy(oof["y_true"].to_numpy(), oof["proba"].to_numpy(), thr_info["chosen_threshold"])
    threshold.save_pr_and_calibration_plots(oof["y_true"].to_numpy(), oof["proba"].to_numpy(), thr_info["chosen_threshold"], figures_dir)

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
    (tables_dir / "threshold_summary.json").write_text(json.dumps(threshold_summary, indent=2))
    print("\n[threshold]"); print(json.dumps(threshold_summary, indent=2))

    # --- 7. Error analysis by slice + one tested change ---
    slice_report = slices.full_slice_report(oof, thr_info["chosen_threshold"])
    slice_report.to_csv(tables_dir / "slice_report.csv", index=False)
    print("\n[slice report]"); print(slice_report.sort_values("average_precision").to_string(index=False))

    oof_perplan = oof.copy()
    oof_perplan["called_global"] = oof_perplan["proba"] >= thr_info["chosen_threshold"]
    oof_perplan["plan_threshold"] = oof_perplan.groupby("plan")["proba"].transform(lambda s: s.quantile(1 - args.capacity))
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
    (tables_dir / "weakest_slice_experiment.json").write_text(json.dumps(policy_experiment, indent=2))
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
    (tables_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    print("\n[paired comparison, held-out test block]"); print(json.dumps(comparison, indent=2))

    print(f"\nDone. Tables in {tables_dir}, figures in {figures_dir}.")


if __name__ == "__main__":
    main()
