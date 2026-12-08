"""Data drift: how far a distribution has moved away from the training data."""

import numpy as np
import pandas as pd

BINS = 10
EPSILON = 1e-4  # stands in for an empty bin, so the logarithm stays finite


def _psi_from_shares(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    """The PSI formula itself: sum of (current - reference) * ln(current / reference)."""
    ref_share = np.clip(ref_share, EPSILON, None)
    cur_share = np.clip(cur_share, EPSILON, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi(reference, current, bins: int = BINS) -> float:
    """Population Stability Index of a numeric `current` sample against `reference`.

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
    ref_share = np.histogram(ref, edges)[0] / len(ref)
    cur_share = np.histogram(cur, edges)[0] / len(cur)
    return _psi_from_shares(ref_share, cur_share)


def category_psi(reference, current) -> float:
    """PSI for a categorical feature: one bin per category.

    A category that appears only in `current` counts too: new values are drift.
    """
    ref_share = pd.Series(reference).astype(str).value_counts(normalize=True)
    cur_share = pd.Series(current).astype(str).value_counts(normalize=True)
    categories = ref_share.index.union(cur_share.index)
    return _psi_from_shares(
        ref_share.reindex(categories, fill_value=0).to_numpy(),
        cur_share.reindex(categories, fill_value=0).to_numpy(),
    )
