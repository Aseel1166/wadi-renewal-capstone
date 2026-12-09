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

from capstone import baselines, compare, cv, dashboard, experiments, leakage_audit, slices, threshold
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
    parser.add_argument("--open", action="store_true",
                        help="start the Streamlit dashboard on this run's results when it finishes")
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
    rule_policy_test = threshold.evaluate_calls(test[TARGET_COL].to_numpy(), rule_predict(test) >= 1)

    threshold_summary = {**thr_info, "dev_oof_policy": dev_policy, "test_policy": test_policy, "test_rule_policy": rule_policy_test}
    (tables_dir / "threshold_summary.json").write_text(json.dumps(threshold_summary, indent=2))
    print("\n[threshold]"); print(json.dumps(threshold_summary, indent=2))

    # --- 2./6. Decision value of the baselines and the model on the validation rows ---
    validation_decisions = threshold.validation_decision_table(oof, thr_info["chosen_threshold"])
    validation_decisions.to_csv(tables_dir / "validation_decisions.csv", index=False)
    print("\n[decision value on validation rows (out-of-fold)]")
    print(validation_decisions[validation_decisions["fold"] == "all"].to_string(index=False))

    # --- 7. Error analysis by slice + one tested change, effect reported on every slice ---
    called_global = oof["proba"].to_numpy() >= thr_info["chosen_threshold"]
    slice_report = slices.full_slice_report(oof, called_global)
    slice_report.to_csv(tables_dir / "slice_report.csv", index=False)
    print("\n[slice report, global threshold]"); print(slice_report.to_string(index=False))

    policy_experiment = slices.compare_policies(
        oof,
        {
            "global threshold": called_global,
            "per-plan capacity": slices.per_plan_capacity_calls(oof, args.capacity),
        },
    )
    policy_experiment.to_csv(tables_dir / "weakest_slice_experiment.csv", index=False)
    print("\n[weakest-slice experiment: effect of per-plan capacity on every slice]")
    print(policy_experiment.to_string(index=False))

    # --- Supporting experiments quoted in the README (dev rows, same folds) ---
    supporting = {
        "rule_exploration": experiments.rule_exploration(dev),
        "hgb_configurations": experiments.hgb_configurations(dev, args.folds),
        "feature_ablation": experiments.feature_ablation(dev, args.folds),
        "visits_trend_experiment": experiments.visits_trend_experiment(dev, thr_info["chosen_threshold"], args.folds),
        "visits_correlation_by_plan": experiments.visits_correlation_by_plan(dev),
    }
    for name, table in supporting.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)
        print(f"\n[{name}]"); print(table.to_string(index=False))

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

    # --- Data for the Streamlit dashboard (src/capstone/app.py) ---
    dashboard_path = dashboard.write(
        dashboard.build_payload(
            settings=settings, df=df, dev=dev, test=test,
            exit_survey_crosstab=exit_survey_crosstab, member_rate_vs_observed=member_rate_vs_observed,
            leak_scores=leak_scores, cv_results=cv_results, oof=oof, thr_info=thr_info,
            test_proba=test_proba_linear, supporting=supporting, comparison=comparison,
        ),
        args.out_dir,
    )

    def _rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return str(path)

    print(f"\nDone. Tables in {_rel(tables_dir)}, figures in {_rel(figures_dir)}.")
    hint = "" if args.out_dir.resolve() == (ROOT / "reports").resolve() else f" {_rel(args.out_dir)}"
    print(f"Dashboard data: {_rel(dashboard_path)}  (open it with: uv run python -m capstone.dashboard{hint})")
    if args.open:
        dashboard.launch(args.out_dir)


if __name__ == "__main__":
    main()
