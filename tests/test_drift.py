"""PSI on synthetic data: no drift, a real shift, a 0/1 feature and edge cases."""

import numpy as np
import pytest

from sentinel.monitoring.drift import category_psi, psi


def test_identical_samples_have_zero_psi():
    sample = np.random.default_rng(1).normal(size=5_000)
    assert psi(sample, sample) == pytest.approx(0.0, abs=1e-9)


def test_same_distribution_is_stable():
    rng = np.random.default_rng(2)
    assert psi(rng.normal(size=10_000), rng.normal(size=10_000)) < 0.1


def test_shifted_distribution_is_significant():
    rng = np.random.default_rng(3)
    assert psi(rng.normal(0, 1, 10_000), rng.normal(1, 1, 10_000)) > 0.25


def test_binary_feature_matches_the_hand_calculation():
    reference = [0] * 70 + [1] * 30  # 30% night-time
    current = [0] * 40 + [1] * 60  # 60% night-time
    assert psi(reference, current) == pytest.approx(0.376, abs=0.001)


def test_missing_values_are_ignored():
    sample = np.random.default_rng(4).normal(size=1_000)
    with_gaps = np.concatenate([sample, [np.nan] * 100])
    assert psi(sample, with_gaps) == pytest.approx(0.0, abs=1e-9)


def test_a_sample_without_values_is_an_error():
    with pytest.raises(ValueError):
        psi([1.0, 2.0], [np.nan])


def test_category_psi_matches_the_hand_calculation():
    reference = ["grocery_pos"] * 70 + ["misc_net"] * 30
    current = ["grocery_pos"] * 40 + ["misc_net"] * 60
    assert category_psi(reference, current) == pytest.approx(0.376, abs=0.001)


def test_a_new_category_counts_as_drift():
    reference = ["grocery_pos"] * 100
    current = ["grocery_pos"] * 50 + ["crypto"] * 50  # never seen in training
    assert category_psi(reference, current) > 0.25
