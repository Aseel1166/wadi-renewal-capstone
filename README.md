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
  membership — no rows were excluded from the population. 12,000 rows total, split
  chronologically into a 10,140-row development set (2025-01-01 to 2026-03-31) and a
  1,860-row test block (2026-04-01 to 2026-06-24), opened once.
- **Costs:** from the dataset's stated decision — a retention call costs **SAR 25** and
  succeeds in retaining a member who would have lapsed **1 time in 4**; a lapsed
  membership costs **SAR 600**; the team can call about **20%** of expiring memberships.
- **Columns left out, and why:** `row_id`, `member_id` are identifiers, not predictive
  features. `exit_survey_score` and `member_lapse_rate` are removed as leakage — see
  §4 for how each was found and what keeping them does to the score.

## 2. Baseline

Both scored on the same chronological validation folds as the real models (§5); numbers
below are the mean over 5 folds.

| Baseline | Ranking score (average precision) | Decision score |
|---|---|---|
| Call nobody (majority class) | 0.230 | SAR 0 net (reference point — the cost of acting on nobody) |
| Card rule: call if visits in the last 30 days ≤ 3 | 0.287 | SAR 13,100 net on the test block (vs SAR 29,575 for the chosen model — see §6) |

The card rule was picked by checking visit-count cutoffs against the dev-set lapse rate:
members with ≤3 visits in the last 30 days lapse at roughly twice the base rate (45.5%
vs 22.8%), and it is a rule a retention agent could apply from a printed list.

## 3. Pipeline and validation

- **Preparation:** one `ColumnTransformer` inside an sklearn `Pipeline`, fit on training
  rows only each fold: numeric columns median-imputed and standardised; categorical
  columns most-frequent-imputed and one-hot encoded. The gradient-boosted model instead
  uses its own native missing-value handling and native categorical support
  (`categorical_features="from_dtype"`), so it needs no imputation or encoding step.
- **Leakage test:** see §4.
- **Validation scheme — chronological, not random or grouped:** the data has both a time
  column and repeated entities (2,936 members, ~4 rows each). Because the real use case
  is "predict the next period from everything known so far," folds are built with
  `sklearn.model_selection.TimeSeriesSplit(n_splits=5)` on the time-sorted dev set — an
  expanding window where every fold trains only on rows strictly before its validation
  rows. A random or member-grouped split would let the model implicitly learn from
  future periods, which never happens in deployment.
- **Test block:** the last 1,860 rows by date (2026-04-01 → 2026-06-24), opened exactly
  once, after every modelling choice (features, model type, threshold) had already been
  fixed from the dev set alone.

## 4. Leakage audit

| Leak | How it was found | Score before (AP) | Score after (AP) |
|---|---|---|---|
| `exit_survey_score` | Cross-tabulated against the target: the column is exactly 0 for every `lapsed=0` row and exactly 1–5 for every `lapsed=1` row — perfect separation. The field is an exit survey, which can only exist once a member has already left. | 1.000 (with this column alone) | 0.532 (removed) |
| `member_lapse_rate` | Grouped by `member_id` and counted distinct values per member: every one of the 2,936 members has exactly 1 distinct value across all of their rows, regardless of date. A rate that never changes across time can only have been computed from that member's whole history — future rows and the outcome itself included. | 0.792 (with this column alone, exit-survey removed) | 0.532 (removed) |

Scores are mean average precision over the same 5 chronological CV folds used
throughout. Removing both leaks drops AP from a trivial 1.000 to a real 0.532 — the
number every other section in this README is built on.

## 5. Models

Mean and spread (std) of average precision over 5 chronological folds, dev set, leaks
already removed:

| Model | Mean AP | Std AP | Mean ROC-AUC | Std ROC-AUC |
|---|---|---|---|---|
| Baseline (card rule) | 0.287 | 0.034 | 0.580 | 0.008 |
| Regularised linear model (logistic regression, L2) | **0.532** | 0.027 | 0.789 | 0.013 |
| Gradient-boosted trees (HistGradientBoostingClassifier) | 0.510 | 0.036 | 0.776 | 0.018 |

The regularised linear model outperforms gradient-boosted trees on every one of the 5
folds, not just on average. This was checked rather than assumed: several
gradient-boosted configurations were tried (shallower trees, lower learning rate,
stronger L2 and leaf-size regularisation), which closed most of an initially larger gap
but never closed it — the signal in this feature set is close enough to linear, and the
training folds small enough (1,690–8,450 rows), that the extra flexibility of boosted
trees does not pay for itself here. §8 confirms this on the held-out test block.
**The regularised linear model is the model used for the threshold, slices and final
comparison below.**

## 6. Metrics and threshold

![Precision-recall curve](reports/figures/precision_recall.png)
![Calibration curve](reports/figures/calibration.png)

Both curves use out-of-fold predictions on the dev set (each row scored by a model that
never saw it in training), so the threshold below is chosen without peeking at the test
block.

- **Break-even probability:** a call only has positive expected value if
  `0.25 × 600 × p − 25 > 0`, i.e. `p > 25 / 150 ≈ 0.167`.
- **Capacity:** the top 20% of dev rows by predicted probability lie above `p ≈ 0.358`.
- **Chosen threshold:** `p* = max(break-even, capacity) ≈ 0.358` — capacity binds first
  here, so the operating rule is "call the top 20% by predicted risk," and every one of
  those calls is already well above break-even.

| | Coverage | Calls made | Recall of true lapsers | False alarms | Net value |
|---|---|---|---|---|---|
| Dev set (out-of-fold, 8,450 rows) | 20.0% | 1,690 | 46.1% | 792 | SAR 92,450 |
| **Test block (held out, 1,860 rows)** | 23.5% | 437 | 48.4% | 167 | **SAR 29,575** |
| Test block, card-rule baseline | 12.2% | 226 | 22.4% | 101 | SAR 13,100 |
| Test block, call nobody | 0% | 0 | 0% | 0 | SAR 0 |

The model's coverage on the test block (23.5%) slightly exceeds the stated 20% capacity.
The threshold is a fixed probability, not a fixed count, and the test block's lapse rate
is higher than the dev set's (30.0% vs 22.8% — see §9), so slightly more than a fifth of
test rows cross `p*`. This is a real limitation of a probability-based threshold under
distribution shift, not a bug — see §9.

## 7. Errors by slice

Computed on the same out-of-fold dev predictions, at the chosen threshold. Full table in
`reports/tables/slice_report.csv`; most informative slices below.

| Slice | n | Lapse rate | Recall | False alarms | Average precision |
|---|---|---|---|---|---|
| plan=annual | 2,161 | 21.8% | 46.3% | 229 | 0.468 |
| **plan=monthly** | 2,115 | 19.1% | **21.8%** | 72 | **0.474** |
| plan=quarterly | 2,130 | 18.9% | 38.2% | 141 | 0.488 |
| plan=student | 2,044 | 32.7% | 65.5% | 350 | 0.624 |

**Worst slice:** `plan=monthly` — tied-lowest average precision (0.474) and by far the
lowest recall (21.8%, vs 46.1% overall): the model catches fewer than a quarter of
monthly members who actually go on to lapse.

**Change tested:** first tried adding an engineered `visits_trend = visits_last_30d −
visits_prev_30d` feature. It changed nothing (overall AP 0.5322 → 0.5293, within noise,
monthly recall unchanged at 21.8%) — expected for a *linear* model, since the trend is an
exact linear combination of two features already in the model; it carries no information
the model didn't already have. This null result is itself informative: the weak slice
isn't missing an engineered feature.

Checking further, `visits_last_30d` correlates with `lapsed` almost identically across
plans (−0.28 to −0.36) — monthly isn't a different *relationship*, it is a lower *base
rate* (19.1%, the lowest of the four plans) combined with one **global** probability
threshold. So the second, more targeted change tested was the **decision rule itself**:
call the top 20% within each plan separately, instead of the top 20% overall.

| Policy | Overall coverage | Overall net value | Recall: annual | Recall: monthly | Recall: quarterly | Recall: student |
|---|---|---|---|---|---|---|
| Global threshold (current) | 20.0% | SAR 92,450 | 46.3% | 21.8% | 38.2% | 65.5% |
| Per-plan relative threshold | 20.0% | SAR 89,725 | 44.4% | **49.9%** | 48.1% | 41.3% |

Effect on every slice: monthly's recall more than doubles (21.8% → 49.9%) and
quarterly's improves too (38.2% → 48.1%), at the cost of student's recall falling by a
third (65.5% → 41.3%) and overall net value dropping 2.9% (SAR 92,450 → 89,725, −2,725).
**Verdict:** kept the global threshold as the primary policy, since it maximises the
stated SAR objective — but this trade-off is documented here as a concrete, numeric
option for Wadi's management if equal treatment across plans matters more than raw SAR.

## 8. Comparison

Paired comparison on the held-out test block (1,860 rows, never used before this point):
challenger (gradient-boosted trees) vs. the regularised linear model, on average
precision.

- Logistic regression: AP = 0.5885. Gradient-boosted trees: AP = 0.5690.
- Point estimate (challenger − baseline): **−0.0195**.
- 95% bootstrap interval (10,000 resamples, seed 201): **[−0.0323, −0.0068]**.
- Minimum worthwhile effect, fixed before this test-block number was computed: **+0.02
  AP** — a challenger must beat the baseline by at least that much to be worth the extra
  model complexity.
- **Verdict: keep the baseline (logistic regression).** The interval is entirely
  negative and does not come close to the minimum worthwhile effect in either direction
  — gradient-boosted trees are confidently *worse* here, not just "not better enough."

## 9. Who is harmed, and limits

- **A missed case (false negative) harms:** the member lapses with no retention offer
  made — Wadi loses the SAR 600 membership and the member loses the chance to stay at a
  discount they might have wanted.
- **A false alarm (false positive) harms:** SAR 25 of agent time is spent on a call the
  member didn't need, and a loyal member receives an unsolicited "are you about to leave"
  call, which risks feeling presumptuous or mildly unwelcome.
- **This validation does not show:**
  - *Causal effect of the call itself.* The 1-in-4 success rate and the SAR costs are
    given inputs, not estimated from this data — the dataset has no record of which
    members were actually called, so no uplift model was fit or could be.
  - *Stability under distribution shift.* The lapse rate rose from 22.8% (dev) to 30.0%
    (test) over just a few months, and the fixed probability threshold overshot the 20%
    capacity target as a result (§6). A production deployment should either refresh the
    threshold periodically or cap by rank rather than by a fixed probability.
  - *Performance on genuinely new clubs, plans or channels* — all categories seen at test
    time were also seen in training; the model has not been checked against a category
    it has never encountered.

## 10. Reproduce

```
git clone <this repository's URL>
cd wadi-renewal-capstone
uv sync
uv run pytest tests/
uv run python -m capstone.run_all
```

Everything above is reproduced by the single `run_all` command: it rebuilds the
dev/test split, reruns the leakage audit, the 5-fold chronological CV comparison, the
cost-based threshold (with the precision-recall and calibration figures saved to
`reports/figures/`), the slice report and policy experiment, and the paired bootstrap
comparison, writing every table in `reports/tables/`. A fixed seed (`201`, in
`capstone.data.SEED`) is used everywhere randomness appears — model fitting and the
10,000-resample bootstrap — so a rerun from a clean clone reproduces the exact numbers in
this file.

**Environment:** Python ≥3.11, dependencies pinned in `pyproject.toml` and locked in
`uv.lock` (pandas 2.2.3, scikit-learn 1.5.2, scipy 1.14.1, matplotlib 3.9.2). `uv sync`
reproduces that exact environment from the lock file.
