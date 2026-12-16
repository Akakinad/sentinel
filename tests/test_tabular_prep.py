"""Neural-network preprocessing: learned from training data only, safe on new data."""

import numpy as np
import pandas as pd

from sentinel.model.tabular_prep import fit_prep

TRAIN = pd.DataFrame(
    {
        "amt": [10.0, 20.0, 30.0, 1000.0],
        "amt_ratio_30d": [1.0, np.nan, 2.0, 3.0],
        "hour": [1, 2, 3, 4],
        "category": ["grocery_pos", "misc_net", "grocery_pos", "travel"],
    }
)
NUMERIC = ["amt", "amt_ratio_30d", "hour"]


def test_training_inputs_are_standardised():
    prep = fit_prep(TRAIN, NUMERIC)
    numeric, _ = prep.transform(TRAIN)
    features = numeric[:, : len(NUMERIC)]
    assert np.allclose(features.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(features.std(axis=0, ddof=1), 1, atol=1e-6)


def test_missing_values_are_filled_and_flagged():
    prep = fit_prep(TRAIN, NUMERIC)
    numeric, _ = prep.transform(TRAIN)
    assert prep.flag_columns == ["amt_ratio_30d"]
    assert not np.isnan(numeric).any()
    assert numeric[:, -1].tolist() == [0.0, 1.0, 0.0, 0.0]


def test_an_unknown_category_gets_code_zero():
    prep = fit_prep(TRAIN, NUMERIC)
    new = TRAIN.assign(category=["grocery_pos", "never_seen", "travel", "misc_net"])
    _, codes = prep.transform(new)
    assert codes[1] == 0
    assert (codes[[0, 2, 3]] > 0).all()


def test_statistics_come_from_training_data_only():
    prep = fit_prep(TRAIN, NUMERIC)
    huge = TRAIN.assign(amt=[1e6, 1e6, 1e6, 1e6])
    numeric, _ = prep.transform(huge)
    assert numeric[:, 0].min() > 3  # far above the training scale, not re-centred
    assert prep.n_inputs == len(NUMERIC) + 1
