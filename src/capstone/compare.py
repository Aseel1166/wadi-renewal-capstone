"""Paired comparison of the challenger against the regularised linear model, on the
held-out test block, with a 95% bootstrap interval against a minimum worthwhile effect
that is fixed here, before the test block is touched.

Minimum worthwhile effect: an improvement is only worth adopting a second model for if it
moves average precision on the test block by at least 0.02 (MIN_WORTHWHILE_EFFECT),
decided from the model/CV comparison stage, before this test-block number was computed.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from capstone.data import SEED

MIN_WORTHWHILE_EFFECT = 0.02
N_BOOTSTRAP = 10_000


def paired_bootstrap_ap_difference(
    y_true: np.ndarray, proba_challenger: np.ndarray, proba_baseline: np.ndarray
) -> dict:
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    diffs = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            diffs[i] = np.nan
            continue
        ap_challenger = average_precision_score(yb, proba_challenger[idx])
        ap_baseline = average_precision_score(yb, proba_baseline[idx])
        diffs[i] = ap_challenger - ap_baseline
    diffs = diffs[~np.isnan(diffs)]
    point_estimate = float(
        average_precision_score(y_true, proba_challenger)
        - average_precision_score(y_true, proba_baseline)
    )
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    if lo > MIN_WORTHWHILE_EFFECT:
        verdict = "adopt challenger"
    elif hi < 0:
        verdict = "keep baseline"
    else:
        verdict = "undecided (interval does not clear the minimum worthwhile effect)"

    return {
        "point_estimate": point_estimate,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "min_worthwhile_effect": MIN_WORTHWHILE_EFFECT,
        "verdict": verdict,
    }
