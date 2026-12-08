"""Data drift: how far a distribution has moved away from the training data."""

import numpy as np

BINS = 10
EPSILON = 1e-4  # stands in for an empty bin, so the logarithm stays finite


def psi(reference, current, bins: int = BINS) -> float:
    """Population Stability Index of `current` against `reference`.

    Bins are cut at the reference deciles, so each holds about 10% of the
    reference data; duplicate cut points are merged, so a 0/1 feature gets two
    bins. Missing values are ignored. Usual reading: below 0.1 stable,
    0.1 to 0.25 a moderate shift, above 0.25 a significant shift.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("both samples need at least one non-missing value")

    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], inner, [np.inf]])

    ref_share = np.clip(np.histogram(ref, edges)[0] / len(ref), EPSILON, None)
    cur_share = np.clip(np.histogram(cur, edges)[0] / len(cur), EPSILON, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
