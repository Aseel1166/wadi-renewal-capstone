<div align="center">

# 🏋️ Wadi Renewal Capstone

### Which members will not renew, and who should the retention team call?

**AE-201 Capstone · Option A: Wadi Fitness Clubs**

Capstone project for [SDAIA Academy](https://github.com/SDAIAAcademy) ([@SDAIAAcademy](https://github.com/SDAIAAcademy))

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2.3-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)
![uv](https://img.shields.io/badge/env-uv%20%2B%20uv.lock-7c3aed)
![Tests](https://img.shields.io/badge/tests-14%20passing-2ea44f)
![Seed](https://img.shields.io/badge/seed-201-8b5cf6)

</div>

---

Wadi Fitness Clubs can call only about a fifth of the members whose memberships are about
to end. This project predicts `lapsed` (the member does not renew) for every expiring
membership, ranks members by risk, and turns that ranking into a call list using the
real costs of the decision. Every number below comes from one command and can be
reproduced from a clean clone.

## ✨ Results at a glance

| | Held-out test block (1,860 rows, opened once) |
|---|---|
| 💰 **Expected net saving** | **SAR 29,650**, 2.3× the simple rule (SAR 13,100) |
| 📞 **Calls made** | 440 (23.7% of memberships) |
| 🎯 **Lapsers caught** | 48.6% (271 of 558) |
| 📈 **Average precision** | 0.589 (a random ranking scores 0.300) |
| 🏆 **Model used** | L2-regularised logistic regression (gradient-boosted trees were tested and rejected) |
| 🔍 **Leaks found and removed** | 2 (`exit_survey_score`, `member_lapse_rate`) |

## 📑 Contents

1. [Workflow](#-workflow)
2. [Technology and platforms](#-technology-and-platforms)
3. [Project structure](#-project-structure)
4. [Requirements: what was done](#-requirements-what-was-done)
   - [1 · Frame the task](#1--frame-the-task)
   - [2 · Establish baselines](#2--establish-baselines)
   - [3 · Prepare and validate](#3--prepare-and-validate)
   - [4 · Audit leakage](#4--audit-leakage)
   - [5 · Train and compare models](#5--train-and-compare-models)
   - [6 · Evaluate and set a threshold](#6--evaluate-and-set-a-threshold)
   - [7 · Analyse errors](#7--analyse-errors)
   - [8 · Compare with uncertainty](#8--compare-with-uncertainty)
   - [9 · Responsible use and reproducibility](#9--responsible-use-and-reproducibility)
5. [Reproduce the results](#-reproduce-the-results)
6. [Interactive dashboard](#-interactive-dashboard)
7. [What-if reruns for the live defence](#-what-if-reruns-for-the-live-defence)

---

## 🔄 Workflow

```mermaid
flowchart LR
    A[("📂 Raw data<br/>12,000 rows")] --> B["✂️ Chronological split<br/>dev 10,140 · test 1,860"]
    B --> C["🔍 Leakage audit<br/>(dev only)"]
    C --> D["🧪 Pipeline<br/>impute · encode · scale"]
    D --> E["📊 5-fold chronological CV<br/>4 candidates, same folds"]
    E --> F["🏆 Model choice<br/>logistic regression"]
    F --> G["🎚️ Cost-based threshold<br/>out-of-fold predictions"]
    G --> H["🔬 Slices and<br/>weakest-slice change"]
    H --> I["🔒 Test block<br/>opened once"]
    I --> J["⚖️ Paired bootstrap<br/>95% CI"]
    J --> K["📈 Reports, figures<br/>and dashboard"]

    style A fill:#2e1065,stroke:#8b5cf6,color:#fff
    style I fill:#5b21b6,stroke:#c4b5fd,color:#fff
    style K fill:#7c3aed,stroke:#ddd6fe,color:#fff
```

Every modelling choice (features, model, threshold) is made on the development period
alone. The test block is touched once, at the end, for the final numbers and the
comparison.

## 🧰 Technology and platforms

| Area | What was used |
|---|---|
| **Language** | Python 3.11 (pinned in `.python-version`) |
| **Environment and packaging** | [uv](https://docs.astral.sh/uv/), with every version locked in `uv.lock` |
| **Data** | pandas 2.2.3, NumPy 2.2.6 |
| **Machine learning** | scikit-learn 1.5.2: `Pipeline`, `ColumnTransformer`, `LogisticRegression`, `HistGradientBoostingClassifier`, `TimeSeriesSplit` |
| **Statistics** | SciPy 1.14.1, paired bootstrap (10,000 resamples) |
| **Figures** | Matplotlib 3.9.2 (report figures), Altair 6.4.0 (dashboard charts) |
| **Dashboard** | Streamlit 1.68.0, English and Arabic |
| **Testing** | pytest 8.3.3, including Streamlit `AppTest` for the dashboard |
| **Editor** | Visual Studio Code |
| **Version control and hosting** | Git and GitHub |
| **Operating system** | Windows 10 (the code is cross-platform) |

## 📁 Project structure

```
wadi-renewal-capstone/
├── data/
│   ├── raw/wadi_renewals.csv      # the dataset (12,000 rows)
│   └── datasets.json              # dataset descriptions, including the stated decision
├── src/capstone/
│   ├── data.py                    # loading, seed, chronological split and folds
│   ├── features.py                # imputation, encoding and scaling
│   ├── models.py                  # logistic regression and gradient-boosted pipelines
│   ├── baselines.py               # no-action and card-rule baselines
│   ├── cv.py                      # cross-validation on the shared folds
│   ├── leakage_audit.py           # leak detection and before/after scores
│   ├── threshold.py               # cost-based threshold, PR and calibration plots
│   ├── slices.py                  # slice report and per-plan policy
│   ├── experiments.py             # supporting experiments
│   ├── compare.py                 # paired bootstrap comparison
│   ├── run_all.py                 # ▶ one command that produces every result
│   ├── dashboard.py               # writes dashboard data and launches the app
│   └── app.py                     # Streamlit dashboard
├── tests/                         # 14 tests: split, folds, leakage, reproducibility, dashboard
├── reports/
│   ├── tables/                    # every table quoted in this README
│   ├── figures/                   # precision-recall and calibration plots
│   ├── dashboard_data.json
│   └── run_log.txt                # console output of the official run
├── docs/                          # dashboard screenshots
├── pyproject.toml · uv.lock · .python-version
└── README.md
```

---

## ✅ Requirements: what was done

| # | Requirement | Brief | Rubric |
|---|---|---|---|
| 1 | 🎯 Frame the task | Call-or-not decision, target `lapsed`, costs SAR 25 vs SAR 600, 20% capacity | Framing and baseline · 15% |
| 2 | 📏 Establish baselines | Call nobody (SAR 0) and a visits ≤ 3 rule (SAR 45,325) on validation rows | Framing and baseline · 15% |
| 3 | 🧪 Prepare and validate | One sklearn pipeline, chronological 5-fold CV on dates, test block opened once | Pipeline and validation · 25% |
| 4 | 🔍 Audit leakage | Two leaks found; AP drops from 1.000 to 0.533 once removed | Leakage audit · 20% |
| 5 | 🏆 Train and compare models | Logistic regression 0.533 ± 0.025 beats boosted trees 0.508 ± 0.034 on all 5 folds | Pipeline and validation · 25% |
| 6 | 🎚️ Evaluate and set a threshold | p\* = 0.358 from costs and capacity; saves SAR 29,650 on the test block | Metrics, threshold and error analysis · 25% |
| 7 | 🔬 Analyse errors | 16 slices; monthly plan weakest; per-plan threshold tested on every slice | Metrics, threshold and error analysis · 25% |
| 8 | ⚖️ Compare with uncertainty | 95% CI [−0.0317, −0.0055] vs a +0.02 minimum; challenger not adopted | Comparison and reproducibility · 15% |
| 9 | 🛡️ Responsible use and reproducibility | Harms both ways, data minimised, 5 limits, seed 201, `uv.lock`, rerun commands | Comparison and reproducibility · 15% |

### 1 · Frame the task

> **Brief:** the task is framed as a call-or-not decision with real costs, so every later
> metric can be turned into riyals.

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
  feature. `exit_survey_score` and `member_lapse_rate` are removed as leakage:
  [requirement 4](#4--audit-leakage) shows how each was found and what keeping them does
  to the score.

### 2 · Establish baselines

> **Brief:** two simple policies set the bar the model has to beat: calling nobody, and a
> rule an agent could apply from a printed list.

Both baselines are scored on the same chronological validation folds as the real models.
Ranking scores are the mean ± std over 5 folds. Decision values are on the 8,353
out-of-fold validation rows (`reports/tables/validation_decisions.csv`, which also has
every fold separately).

| Baseline | Average precision | Calls | Recall of lapsers | Net value (validation rows) |
|---|---|---|---|---|
| Call nobody (majority class / no action) | 0.230 ± 0.030 | 0 | 0% | SAR 0 (reference point) |
| Card rule: call if visits in the last 30 days ≤ 3 | 0.288 ± 0.034 | 1,019 (12.2%) | 24.5% | SAR 45,325 |
| *For comparison: chosen model at p\* (requirement 6)* | *0.533 ± 0.025* | *1,671 (20.0%)* | *46.2%* | *SAR 92,025* |

The card rule was picked by checking visit-count cut-offs against the dev-set lapse rate
(`reports/tables/rule_exploration.csv`). Members with ≤ 3 visits in the last 30 days are
12.2% of dev rows and lapse at twice the base rate (45.5% vs 22.8%).

### 3 · Prepare and validate

> **Brief:** all preparation lives in one pipeline refit inside every fold, and the
> validation follows time, because the real use is predicting next month from the past.

- **Preparation:** one `ColumnTransformer` inside an sklearn `Pipeline`, fit on training
  rows only in each fold. Numeric columns are median-imputed and standardised;
  categorical columns are most-frequent-imputed and one-hot encoded. The gradient-boosted
  model instead uses its own native missing-value handling and native categorical support
  (`categorical_features="from_dtype"`), so it needs no imputation or encoding step.
- **Leakage test:** `tests/test_leakage_excluded_from_pipeline.py` checks that neither
  fitted model can see a leaky column.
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

### 4 · Audit leakage

> **Brief:** two columns gave the model the answer. Each was traced to its cause, measured,
> and removed; the honest score is 0.533, not 1.000.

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

Every remaining column was also scanned on its own: none separates the target
suspiciously (best single-column ROC-AUC is about 0.71, for `visits_last_30d`), and age
is the only column with missing values (10.9%), with no large lapse-rate difference
between missing and present.

### 5 · Train and compare models

> **Brief:** the baselines, a regularised linear model and gradient-boosted trees were all
> scored on identical folds. The simpler linear model wins on every fold.

Mean and spread (std) over 5 chronological folds, dev set, leaks already removed
(`reports/tables/cv_summary.csv`, per fold in `cv_results_by_fold.csv`):

| Model | Mean AP | Std AP | Mean ROC-AUC | Std ROC-AUC |
|---|---|---|---|---|
| Majority / no action | 0.230 | 0.030 | 0.500 | 0.000 |
| Baseline (card rule) | 0.288 | 0.034 | 0.580 | 0.010 |
| **Regularised linear model (logistic regression, L2)** | **0.533** | 0.025 | **0.789** | 0.013 |
| Gradient-boosted trees (HistGradientBoostingClassifier) | 0.508 | 0.034 | 0.775 | 0.018 |

Four gradient-boosted settings were compared on the same folds
(`reports/tables/hgb_configurations.csv`):

| Gradient-boosted configuration | Mean AP | Std AP |
|---|---|---|
| sklearn defaults (31 leaves, learning rate 0.1) | 0.475 | 0.051 |
| Shallower trees (7 leaves) | 0.510 | 0.035 |
| + lower learning rate (0.03, 300 iterations) | 0.510 | 0.034 |
| + L2 1.0 and min 50 rows per leaf (**final**) | 0.508 | 0.034 |

Shallower trees close most of the gap, and the last three settings are within about
0.001 AP of each other, well inside the fold-to-fold spread; the most regularised one was
kept. None reaches the linear model (0.533). The signal in this feature set is close to
linear and the training folds are small, so the extra flexibility of boosted trees does
not pay for itself. [Requirement 8](#8--compare-with-uncertainty) confirms this on the
test block. **The linear model is used for the threshold, slices and final comparison.**

### 6 · Evaluate and set a threshold

> **Brief:** the threshold comes from the costs, not from a default of 0.5. Capacity binds
> first, so the rule is "call the top 20% by risk", and every call is above break-even.

<p align="center">
  <img src="reports/figures/precision_recall.png" alt="Precision-recall curve" width="48%">
  <img src="reports/figures/calibration.png" alt="Calibration curve" width="48%">
</p>

Both curves use out-of-fold predictions on the dev set (each row scored by a model that
never saw it in training), so the threshold is chosen without looking at the test block.

**Reading the calibration plot:** the points follow the diagonal closely but sit slightly
above it. The model under-predicts a little: mean predicted probability is 0.212 against
an observed lapse rate of 0.231 (Brier score 0.143), with the largest gap in the middle
bins (predicted ≈ 0.18, observed ≈ 0.22). This fits the rising lapse rate over time, since
each fold trains on earlier, lower-rate periods. It does not change the decision, because
capacity, not break-even, sets `p*`. It is one more reason to refresh the model and
threshold regularly.

- **Break-even probability:** a call only has positive expected value if
  `0.25 × 600 × p − 25 > 0`, so `p > 25 / 150 ≈ 0.167`.
- **Capacity:** the top 20% of out-of-fold dev rows by predicted probability lie above
  `p ≈ 0.358`.
- **Chosen threshold:** `p* = max(break-even, capacity) ≈ 0.358`.

| | Coverage | Calls made | Recall of true lapsers | False alarms | Net value |
|---|---|---|---|---|---|
| Dev set (out-of-fold, 8,353 rows) | 20.0% | 1,671 | 46.2% | 779 | SAR 92,025 |
| **Test block (held out, 1,860 rows)** | 23.7% | 440 | 48.6% | 169 | **SAR 29,650** |
| Test block, card-rule baseline | 12.2% | 226 | 22.4% | 101 | SAR 13,100 |
| Test block, call nobody | 0% | 0 | 0% | 0 | SAR 0 |

Net value = SAR 150 expected saving (0.25 × 600) for each true lapser called, minus SAR 25
for every call. Coverage on the test block (23.7%) is above the 20% capacity: the
threshold is a fixed probability, not a fixed count, and the test block's lapse rate is
higher than the dev set's (30.0% vs 22.8%), so more than a fifth of test rows cross `p*`.
This is a real limitation of a probability threshold under distribution shift, not a bug
(see requirement 9).

### 7 · Analyse errors

> **Brief:** results were broken down by plan, tenure and club. Monthly members are the
> weakest slice; a per-plan threshold fixes their recall, at a small cost in total value.

Computed on the same out-of-fold dev predictions, at the chosen threshold. All 16 slices
are in `reports/tables/slice_report.csv` (count, lapse rate, coverage, recall, false
alarms, net value and average precision).

| Slice | n | Lapse rate | Recall | False alarms | Average precision |
|---|---|---|---|---|---|
| plan=annual | 2,139 | 21.8% | 46.7% | 226 | 0.472 |
| **plan=monthly** | 2,094 | 19.2% | **21.4%** | 71 | 0.477 |
| plan=quarterly | 2,101 | 19.0% | 39.0% | 135 | 0.492 |
| plan=student | 2,019 | 32.7% | 65.5% | 347 | 0.623 |
| tenure new (< 6 months) | 396 | 31.6% | 48.0% | 57 | 0.560 |
| tenure established (6–23 months) | 3,763 | 25.9% | 52.9% | 441 | 0.559 |
| tenure veteran (24+ months) | 4,194 | 19.7% | 38.2% | 281 | 0.492 |
| club with lowest AP (WADI-A) | 903 | 19.9% | 35.6% | 54 | 0.484 |
| club with highest AP (WADI-I) | 1,051 | 25.7% | 57.0% | 126 | 0.617 |

**Weakest slice:** `plan=monthly`. Its ranking quality is close to the other plans (AP
0.477), but its recall is by far the lowest: the model catches only 21.4% of monthly
members who go on to lapse, against 46.2% overall.

**First change tried:** an engineered `visits_trend = visits_last_30d − visits_prev_30d`
feature (`reports/tables/visits_trend_experiment.csv`). It changed nothing: out-of-fold
AP stays at 0.5302 and monthly recall at 21.4%. This is expected for a linear model,
because the trend is an exact linear combination of two features already in it.

**Why the tested change targets the decision rule:** `visits_last_30d` correlates with
`lapsed` almost identically in every plan, from −0.28 to −0.36
(`visits_correlation_by_plan.csv`). Monthly members don't have a different relationship;
they have the lowest base rate, so one global threshold puts few of them above `p*`. The
change tested was therefore: **call the top 20% within each plan separately**.

Effect on every slice (`reports/tables/weakest_slice_experiment.csv` has all 16 slices
under both policies):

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

Monthly recall more than doubles (21.4% → 48.8%) and quarterly improves (39.0% → 49.3%);
student recall falls by over a third (65.5% → 41.1%). Overall net value drops 3.0%
(SAR 92,025 → 89,300). **Verdict:** the global threshold stays as the primary policy
because it maximises the stated SAR objective. The per-plan policy is documented as a
concrete option if equal treatment across plans matters more than raw SAR.

### 8 · Compare with uncertainty

> **Brief:** the challenger was compared on the same test rows with a 95% interval and a
> minimum effect fixed in advance. It is confidently worse, so it is not adopted.

Paired comparison on the held-out test block (1,860 rows, never used before this point):
gradient-boosted trees (challenger) against the regularised linear model, on average
precision, scored on the same rows (`reports/tables/comparison.json`).

| | Value |
|---|---|
| Logistic regression AP | 0.5885 |
| Gradient-boosted trees AP | 0.5700 |
| Point estimate (challenger − linear) | **−0.0185** |
| 95% paired bootstrap interval (10,000 resamples, seed 201) | **[−0.0317, −0.0055]** |
| Minimum worthwhile effect (fixed in `capstone.compare` before the test result) | **+0.02 AP** |

**Verdict: do not adopt the challenger; keep logistic regression.** The whole interval is
below zero, so gradient-boosted trees are confidently worse here. Even the most
favourable end (−0.0055) is far below the +0.02 needed to adopt them.

### 9 · Responsible use and reproducibility

> **Brief:** both kinds of error hurt someone, only the data that earns its place is kept,
> and the limits of this validation are stated plainly.

- **A missed case (false negative) harms:** the member lapses with no retention offer
  made. Wadi loses the SAR 600 membership, and the member loses the chance to stay with
  an offer they might have wanted.
- **A false alarm (false positive) harms:** SAR 25 of agent time is spent on a call the
  member didn't need, and a loyal member receives an unsolicited "are you about to leave"
  call, which can feel presumptuous or unwelcome.
- **Data kept to what is needed:** identifiers, the time index and both leaky columns
  are excluded. A feature ablation (`reports/tables/feature_ablation.csv`) checked
  whether the personal and payment attributes earn their place: removing `age` drops CV
  AP from 0.533 to 0.503, `joined_channel` to 0.510 and `payment_method` to 0.518, so
  each is kept. `age` is a personal attribute; before deployment, recall should also be
  checked by age group so that no age group is systematically under-served.
- **This validation does not show:**
  1. *Causal effect of the call itself.* The 1-in-4 success rate and the SAR costs are
     given inputs, not estimated from this data; the dataset has no record of who was
     called, so no uplift model could be fit.
  2. *Stability under distribution shift.* The lapse rate rose from 22.8% (dev) to 30.0%
     (test) within a few months, and the fixed probability threshold overshot the 20%
     capacity. A deployment should refresh the threshold periodically or cap by rank.
  3. *Performance on new clubs, plans or channels.* Every category in the test block was
     also seen in training.
  4. *Data quality of member IDs.* 75 rows share a `member_id` and `period_end` with
     another row but differ in plan, age and other fields, which looks like ID
     collisions in the source data. They were kept as separate memberships; with
     chronological folds both rows of a pair always fall on the same side of every split.
  5. *A single held-out period.* The test block covers about 3 months, which is why the
     comparison reports an interval and not just a point estimate.
- **Reproducibility:** fixed seed `201` (`capstone.data.SEED`), environment locked in
  `uv.lock` with Python pinned in `.python-version`, and the rerun commands below. A
  rerun from a clean clone reproduces the exact numbers in this file;
  `reports/run_log.txt` is the console output of that run.

---

## 🚀 Reproduce the results

**Prerequisites:** Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv installs Python 3.11 and the exact locked dependencies by itself.

```bash
git clone https://github.com/Aseel1166/wadi-renewal-capstone.git
cd wadi-renewal-capstone
uv sync                               # create the environment from uv.lock
uv run pytest tests/                  # 14 tests
uv run python -m capstone.run_all     # rebuild every table, figure and number above
```

`run_all` rebuilds the dev/test split, reruns the leakage audit, the 5-fold
chronological CV comparison, the cost-based threshold (saving both figures to
`reports/figures/`), the slice report and policy experiment, the supporting experiments
and the paired bootstrap comparison, and writes every table to `reports/tables/`.

## 📊 Interactive dashboard

```bash
uv run python -m capstone.dashboard   # opens http://localhost:8501
```

<p align="center">
  <img src="docs/dashboard-home.png" alt="Dashboard home page" width="49%">
  <img src="docs/dashboard-requirement.png" alt="Dashboard requirement page" width="49%">
</p>

The dashboard (`src/capstone/app.py`, English by default, Arabic from the sidebar) walks
through all nine requirements. The home page maps each one to its result; each
requirement page quotes the guideline word for word, ticks off every item it asks for,
and shows the evidence.

- **Requirement 6 page:** a capacity slider and an automatic or manual threshold. Moving
  them recomputes coverage, recall, false alarms, net value and the slices with the
  project's own functions, so the numbers match `run_all` exactly
  (`tests/test_dashboard_app.py` checks this). A changed setting is labelled as a
  what-if; the official numbers use the original settings.
- **Requirement 3 page:** retrain with a different test start or fold count. This runs
  `run_all` into `runs/` and switches the dashboard to that run.

## 🎛️ What-if reruns for the live defence

The split, number of folds, capacity and threshold can also be changed from the command
line. Use `--out-dir` so the committed results in `reports/` are not overwritten:

```bash
uv run python -m capstone.run_all --test-start 2026-03-01 --out-dir runs/split_march
uv run python -m capstone.run_all --folds 3              --out-dir runs/three_folds
uv run python -m capstone.run_all --capacity 0.30        --out-dir runs/capacity_30
uv run python -m capstone.run_all --threshold 0.25       --out-dir runs/threshold_025
uv run python -m capstone.dashboard runs/split_march     # view any run in the dashboard
```

`--threshold` forces a fixed operating probability instead of `max(break-even,
capacity)`. Each run records its settings in `tables/run_settings.json`. `runs/` is
git-ignored.

---

<div align="center">

Built for the AE-201 capstone at **[SDAIA Academy](https://github.com/SDAIAAcademy)** 🇸🇦

</div>
