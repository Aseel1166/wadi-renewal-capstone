# Wadi Renewal Capstone

Predicts which Wadi Fitness Clubs memberships ending soon will not be renewed, so a
retention team can spend a limited number of calls on the members most likely to leave.

## 1. Framing

- **Decision:** before a member's `period_end`, a retention agent decides whether to make
  a retention call with an offer. Capacity is limited: the team can call roughly a fifth
  of expiring memberships in any period.
- **Target, unit, moment:** target is `lapsed` (1 = did not renew). One row is one
  membership approaching its `period_end`. The prediction is made just before that date,
  using only information available up to that point.
- **Population:** every row in the dataset already represents an eligible expiring
  membership, so no rows were excluded from the population. 12,000 rows in total, split
  chronologically into a 10,140-row development set (2025-01-01 to 2026-03-31) and a
  1,860-row test block (2026-04-01 to 2026-06-24), opened once.
- **Costs:** from the dataset's stated decision. A retention call costs **SAR 25** and
  keeps a member who would have lapsed **1 time in 4**. A lapsed membership costs
  **SAR 600**. The team can call about **20%** of expiring memberships.
- **Columns left out, and why:** `row_id` and `member_id` are identifiers, not
  predictive features. `period_end` is the time index used for splitting, not a
  feature. `exit_survey_score` and `member_lapse_rate` are removed as leakage: §4 shows
  how each was found and what keeping them does to the score.

## 2. Baseline

Both baselines are scored on the same chronological validation folds as the real models
(§3, §5). Ranking scores are the mean ± std over 5 folds. Decision values are on the
8,353 out-of-fold validation rows (`reports/tables/validation_decisions.csv`, which also
has every fold separately).

| Baseline | Average precision | Calls | Recall of lapsers | Net value (validation rows) |
|---|---|---|---|---|
| Call nobody (majority class / no action) | 0.230 ± 0.030 | 0 | 0% | SAR 0 (reference point) |
| Card rule: call if visits in the last 30 days ≤ 3 | 0.288 ± 0.034 | 1,019 (12.2%) | 24.5% | SAR 45,325 |
| *For comparison: chosen model at p\* (§6)* | *0.533 ± 0.025* | *1,671 (20.0%)* | *46.2%* | *SAR 92,025* |

The card rule was picked by checking visit-count cut-offs against the dev-set lapse rate
(`reports/tables/rule_exploration.csv`). Members with ≤3 visits in the last 30 days are
12.2% of dev rows and lapse at twice the base rate (45.5% vs 22.8%). It is also a rule a
retention agent could apply from a printed list.

## 3. Pipeline and validation

- **Preparation:** one `ColumnTransformer` inside an sklearn `Pipeline`, fit on training
  rows only in each fold. Numeric columns are median-imputed and standardised;
  categorical columns are most-frequent-imputed and one-hot encoded. The gradient-boosted
  model instead uses its own native missing-value handling and native categorical support
  (`categorical_features="from_dtype"`), so it needs no imputation or encoding step.
- **Leakage test:** see §4. `tests/test_leakage_excluded_from_pipeline.py` checks that
  neither fitted model can see a leaky column.
- **Validation scheme: chronological, not random or grouped.** The data has both a time
  column and repeated entities (2,936 members, about 4 rows each). The real use is
  "predict the next period from everything known so far", so folds are an expanding
  window over **dates** (`capstone.data.chronological_folds`): sklearn's
  `TimeSeriesSplit(n_splits=5)` is applied to the sorted unique `period_end` dates and
  mapped back to rows. Every fold trains only on dates strictly before the first date it
  validates on, and no date is split across a fold boundary (`tests/test_folds.py`).
  Training folds grow from 1,787 to 8,417 rows. A random or member-grouped split would
  let the model learn from future periods, which never happens in deployment.
- **One set of folds:** the CV comparison, the leakage audit, the out-of-fold threshold,
  the slices and the supporting experiments all call the same function, so they see
  identical folds.
- **Test block:** the last 1,860 rows by date (2026-04-01 → 2026-06-24), opened once,
  after every modelling choice (features, model type, threshold) had been fixed from the
  dev set alone. Leakage detection also runs on dev rows only.

## 4. Leakage audit

How each leak was found (dev rows only):

- **`exit_survey_score`:** cross-tabulated against the target
  (`reports/tables/leakage_exit_survey_crosstab.csv`). It is exactly 0 for all 7,827
  `lapsed=0` rows and 1–5 for all 2,313 `lapsed=1` rows: perfect separation. It is an
  exit survey, which can only exist after a member has already left.
- **`member_lapse_rate`:** grouped by `member_id`. All 2,793 dev members have exactly one
  distinct value across all of their rows, regardless of date
  (`leakage_member_rate_nunique.csv`). A history-based rate should change as new periods
  arrive. Comparing it with each member's own observed dev lapse rate
  (`leakage_member_rate_vs_observed.csv`): it is **exactly equal for 74.4% of members**
  (correlation 0.949). It is the target averaged over the member's rows, and where it
  differs, it also averages rows after the dev period, which means future outcomes.

Score before and after removal: logistic regression average precision, mean ± std over
the same 5 chronological folds (`reports/tables/leakage_before_after.csv`):

| Feature set | Mean AP | Std AP |
|---|---|---|
| `exit_survey_score` alone | 1.000 | 0.000 |
| `member_lapse_rate` alone | 0.660 | 0.036 |
| Final features + both leaks | 1.000 | 0.000 |
| Final features + `exit_survey_score` | 1.000 | 0.000 |
| Final features + `member_lapse_rate` | 0.791 | 0.028 |
| **Final features (both leaks removed)** | **0.533** | **0.025** |

Removing both leaks drops AP from a trivial 1.000 to a real 0.533, the number the rest
of this README is built on. I also scanned every remaining column on its own: none
separates the target suspiciously (best single-column ROC-AUC is about 0.71, for
`visits_last_30d`), and age is the only column with missing values (10.9%), with no
large lapse-rate difference between missing and present.

## 5. Models

Mean and spread (std) over 5 chronological folds, dev set, leaks already removed
(`reports/tables/cv_summary.csv`, per fold in `cv_results_by_fold.csv`):

| Model | Mean AP | Std AP | Mean ROC-AUC | Std ROC-AUC |
|---|---|---|---|---|
| Majority / no action | 0.230 | 0.030 | 0.500 | 0.000 |
| Baseline (card rule) | 0.288 | 0.034 | 0.580 | 0.010 |
| Regularised linear model (logistic regression, L2) | **0.533** | 0.025 | **0.789** | 0.013 |
| Gradient-boosted trees (HistGradientBoostingClassifier) | 0.508 | 0.034 | 0.775 | 0.018 |

The regularised linear model beats gradient-boosted trees on all 5 folds, not just on
average. I checked this rather than assuming it. Four gradient-boosted settings were
compared on the same folds (`reports/tables/hgb_configurations.csv`):

| Gradient-boosted configuration | Mean AP | Std AP |
|---|---|---|
| sklearn defaults (31 leaves, learning rate 0.1) | 0.475 | 0.051 |
| Shallower trees (7 leaves) | 0.510 | 0.035 |
| + lower learning rate (0.03, 300 iterations) | 0.510 | 0.034 |
| + L2 1.0 and min 50 rows per leaf (**final**) | 0.508 | 0.034 |

Shallower trees close most of the gap to the linear model, and the last three settings
are within about 0.001 AP of each other, well inside the fold-to-fold spread. I kept the most
regularised one. None of them reaches the linear model (0.533). The signal in this
feature set is close to linear, and the training folds are small, so the extra
flexibility of boosted trees does not pay for itself here. §8 confirms this on the
held-out test block. **The regularised linear model is the model used for the
threshold, slices and final comparison below.**

## 6. Metrics and threshold

![Precision-recall curve](reports/figures/precision_recall.png)
![Calibration curve](reports/figures/calibration.png)

Both curves use out-of-fold predictions on the dev set (each row scored by a model that
never saw it in training), so the threshold below is chosen without looking at the test
block.

**Reading the calibration plot:** the points follow the diagonal closely but sit slightly
above it. The model under-predicts a little: mean predicted probability is 0.212 against
an observed lapse rate of 0.231 (Brier score 0.143), with the largest gap in the middle
bins (predicted ≈0.18, observed ≈0.22). This fits the rising lapse rate over time, since
each fold trains on earlier, lower-rate periods. It does not change the decision here,
because capacity, not break-even, sets `p*` (below). It is one more reason to refresh
the model and threshold regularly (§9).

- **Break-even probability:** a call only has positive expected value if
  `0.25 × 600 × p − 25 > 0`, so `p > 25 / 150 ≈ 0.167`.
- **Capacity:** the top 20% of out-of-fold dev rows by predicted probability lie above
  `p ≈ 0.358`.
- **Chosen threshold:** `p* = max(break-even, capacity) ≈ 0.358`. Capacity binds first
  here, so the operating rule is "call the top 20% by predicted risk", and every one of
  those calls is already well above break-even.

| | Coverage | Calls made | Recall of true lapsers | False alarms | Net value |
|---|---|---|---|---|---|
| Dev set (out-of-fold, 8,353 rows) | 20.0% | 1,671 | 46.2% | 779 | SAR 92,025 |
| **Test block (held out, 1,860 rows)** | 23.7% | 440 | 48.6% | 169 | **SAR 29,650** |
| Test block, card-rule baseline | 12.2% | 226 | 22.4% | 101 | SAR 13,100 |
| Test block, call nobody | 0% | 0 | 0% | 0 | SAR 0 |

Net value = SAR 150 expected saving (0.25 × 600) for each true lapser called, minus SAR 25
for every call. The model's coverage on the test block (23.7%) is above the 20% capacity.
The threshold is a fixed probability, not a fixed count, and the test block's lapse rate
is higher than the dev set's (30.0% vs 22.8%), so more than a fifth of test rows cross
`p*`. This is a real limitation of a probability-based threshold under distribution
shift, not a bug (see §9).

## 7. Errors by slice

Computed on the same out-of-fold dev predictions, at the chosen threshold. All 16 slices
are in `reports/tables/slice_report.csv` (plan, tenure bucket and club, each with count,
lapse rate, coverage, recall, false alarms, net value and average precision).

| Slice | n | Lapse rate | Recall | False alarms | Average precision |
|---|---|---|---|---|---|
| plan=annual | 2,139 | 21.8% | 46.7% | 226 | 0.472 |
| **plan=monthly** | 2,094 | 19.2% | **21.4%** | 71 | 0.477 |
| plan=quarterly | 2,101 | 19.0% | 39.0% | 135 | 0.492 |
| plan=student | 2,019 | 32.7% | 65.5% | 347 | 0.623 |
| tenure new (<6 months) | 396 | 31.6% | 48.0% | 57 | 0.560 |
| tenure established (6–23 months) | 3,763 | 25.9% | 52.9% | 441 | 0.559 |
| tenure veteran (24+ months) | 4,194 | 19.7% | 38.2% | 281 | 0.492 |
| club with lowest AP (WADI-A) | 903 | 19.9% | 35.6% | 54 | 0.484 |
| club with highest AP (WADI-I) | 1,051 | 25.7% | 57.0% | 126 | 0.617 |

**Weakest slice:** `plan=monthly`. Its ranking quality is close to the other plans (AP
0.477, second lowest after annual at 0.472), but its recall is by far the lowest: the
model catches only 21.4% of monthly members who go on to lapse, against 46.2% overall.

**First change tried:** adding an engineered `visits_trend = visits_last_30d −
visits_prev_30d` feature (`reports/tables/visits_trend_experiment.csv`). It changed
nothing: out-of-fold AP stays at 0.5302 and monthly recall stays at 21.4%. This is
expected for a *linear* model, because the trend is an exact linear combination of two
features already in the model, so it adds no new information. The weak slice is not
missing an engineered feature.

**Why the second change targets the decision rule:** `visits_last_30d` correlates with
`lapsed` almost identically in every plan, from −0.28 to −0.36
(`visits_correlation_by_plan.csv`). Monthly members don't have a different
*relationship*. They have the lowest *base rate* of the four plans, and one **global**
probability threshold puts few of them above `p*`. So the change tested was the decision
rule itself: **call the top 20% within each plan separately**, instead of the top 20%
overall.

Effect on every slice (`reports/tables/weakest_slice_experiment.csv` has coverage,
recall, false alarms and net value for all 16 slices under both policies):

| Slice | Recall, global | Recall, per-plan | Net value, global | Net value, per-plan |
|---|---|---|---|---|
| **Overall** | 46.2% | 45.3% | SAR 92,025 | SAR 89,300 |
| plan=annual | 46.7% | 45.0% | 21,600 | 20,800 |
| **plan=monthly** | **21.4%** | **48.8%** | 8,975 | 18,925 |
| plan=quarterly | 39.0% | 49.3% | 16,125 | 19,025 |
| plan=student | 65.5% | 41.1% | 45,325 | 30,550 |
| tenure new | 48.0% | 48.0% | 6,075 | 6,175 |
| tenure established | 52.9% | 51.9% | 53,475 | 51,825 |
| tenure veteran | 38.2% | 37.1% | 32,475 | 31,300 |
| clubs (range of change) | | −5.5 to +3.7 pts | | −1,625 to +925 per club |

Monthly recall more than doubles (21.4% → 48.8%) and quarterly improves (39.0% → 49.3%).
In exchange, student recall falls by over a third (65.5% → 41.1%). Tenure slices move by
about one point at most, and clubs by a few points either way. Overall net value drops
3.0% (SAR 92,025 → 89,300, −2,725). **Verdict:** I kept the global threshold as the
primary policy because it maximises the stated SAR objective. The trade-off is
documented here as a concrete, numeric option for Wadi's management if equal treatment
across plans matters more than raw SAR.

## 8. Comparison

Paired comparison on the held-out test block (1,860 rows, never used before this point):
the challenger (gradient-boosted trees) against the regularised linear model, on average
precision, scored on the same rows (`reports/tables/comparison.json`).

- Logistic regression: AP = 0.5885. Gradient-boosted trees: AP = 0.5700.
- Point estimate (challenger − linear): **−0.0185**.
- 95% paired bootstrap interval (10,000 resamples of the same rows for both models,
  seed 201): **[−0.0317, −0.0055]**.
- Minimum worthwhile effect, fixed in `capstone.compare` before the test-block number was
  computed: **+0.02 AP**. A challenger must beat the linear model by at least that much
  to be worth the extra model complexity.
- **Verdict: do not adopt the challenger; keep logistic regression.** The whole interval
  is below zero, so gradient-boosted trees are confidently *worse* here. Even the most
  favourable end of the interval (−0.0055) is far below the +0.02 needed to adopt them.

## 9. Who is harmed, and limits

- **A missed case (false negative) harms:** the member lapses with no retention offer
  made. Wadi loses the SAR 600 membership, and the member loses the chance to stay with
  an offer they might have wanted.
- **A false alarm (false positive) harms:** SAR 25 of agent time is spent on a call the
  member didn't need, and a loyal member receives an unsolicited "are you about to leave"
  call, which can feel presumptuous or unwelcome.
- **Data kept to what is needed:** identifiers, the time index and both leaky columns
  are excluded from the model. A feature ablation (`reports/tables/feature_ablation.csv`)
  checked whether the personal and payment attributes earn their place. Removing `age`
  drops CV AP from 0.533 to 0.503, `joined_channel` to 0.510 and `payment_method` to
  0.518, so each is kept. `age` is a personal attribute. Before deployment, recall should
  also be checked by age group, so that older or younger members are not systematically
  under-served by the calls.
- **This validation does not show:**
  - *Causal effect of the call itself.* The 1-in-4 success rate and the SAR costs are
    given inputs, not estimated from this data. The dataset has no record of which
    members were actually called, so no uplift model was fit or could be.
  - *Stability under distribution shift.* The lapse rate rose from 22.8% (dev) to 30.0%
    (test) within a few months, and the fixed probability threshold overshot the 20%
    capacity as a result (§6). A deployment should refresh the threshold periodically or
    cap by rank rather than by a fixed probability.
  - *Performance on new clubs, plans or channels.* Every category in the test block was
    also seen in training, so the model has not been checked on an unseen category.
  - *Data quality of member IDs.* 75 rows share a `member_id` and `period_end` with
    another row but differ in plan, age and other fields, which looks like ID collisions
    in the source data rather than true duplicates. They were kept as separate
    memberships. With chronological folds, both rows of a pair always fall on the same
    side of every split.
  - *A single held-out period.* The test block covers about 3 months. One period is a
    narrow check, which is why the comparison in §8 reports an interval and not just a
    point estimate.

## 10. Reproduce

```
git clone <this repository's URL>
cd wadi-renewal-capstone
uv sync
uv run pytest tests/
uv run python -m capstone.run_all
```

The single `run_all` command reproduces everything above. It rebuilds the dev/test
split, reruns the leakage audit, the 5-fold chronological CV comparison, the cost-based
threshold (saving the precision-recall and calibration figures to `reports/figures/`),
the slice report and policy experiment, the supporting experiments and the paired
bootstrap comparison, and writes every table in `reports/tables/`. A fixed seed (`201`,
in `capstone.data.SEED`) is used everywhere randomness appears (model fitting and the
10,000-resample bootstrap), and rows are sorted stably, so a rerun from a clean clone
reproduces the exact numbers in this file. `reports/run_log.txt` is the console output
of that run.

**Interactive dashboard.** `run_all` also writes `reports/dashboard_data.json`, which a
Streamlit app (`src/capstone/app.py`, Arabic and English) turns into a walkthrough of all
nine requirements with the charts and tables above. Start it with:

```
uv run python -m capstone.dashboard
```

It opens at `http://localhost:8501`. The sidebar has a capacity slider and an
automatic/manual threshold. Moving them recomputes coverage, recall, false alarms, net
value, the slice table and the per-plan experiment with the project's own functions
(`capstone.threshold.evaluate_calls`, `capstone.slices`), so the numbers match `run_all`
exactly (`tests/test_dashboard_app.py` checks this). A slider setting is a what-if, and the
page labels it as one; the official numbers are the ones at the original settings. The
sidebar can also retrain with a different test start or fold count: it runs `run_all` into
`runs/` and switches the page to that run.

**What-if reruns.** The split, number of folds, capacity and threshold can be changed
from the command line. Use `--out-dir` so the committed results in `reports/` are not
overwritten:

```
uv run python -m capstone.run_all --test-start 2026-03-01 --out-dir runs/split_march
uv run python -m capstone.run_all --folds 3 --out-dir runs/three_folds
uv run python -m capstone.run_all --capacity 0.30 --out-dir runs/capacity_30
uv run python -m capstone.run_all --threshold 0.25 --out-dir runs/threshold_025
uv run python -m capstone.dashboard runs/split_march
```

`--threshold` forces a fixed operating probability instead of `max(break-even,
capacity)`. Each run records its settings in `tables/run_settings.json`. `runs/` is
git-ignored.

**Environment:** Python 3.11 (pinned in `.python-version`, so `uv` picks the same interpreter). Dependencies are pinned in `pyproject.toml` and locked in
`uv.lock` (pandas 2.2.3, scikit-learn 1.5.2, scipy 1.14.1, matplotlib 3.9.2, streamlit 1.68.0 for the
dashboard; pytest 8.3.3 for tests). `uv sync` reproduces that exact environment from the lock file.
