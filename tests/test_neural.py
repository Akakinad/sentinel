"""The comparison MLP: it learns a simple pattern and is repeatable. Needs PyTorch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sentinel.model.neural import FraudMLP, predict, train_mlp  # noqa: E402


def toy_split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fraud whenever the first input is high: an easy pattern to learn."""
    rng = np.random.default_rng(seed)
    numeric = rng.normal(size=(n, 3)).astype(np.float32)
    category = rng.integers(0, 4, size=n).astype(np.int64)
    labels = (numeric[:, 0] > 1.5).astype(np.int64)
    return numeric, category, labels


def test_output_is_one_probability_per_row():
    model = FraudMLP(n_inputs=3, n_categories=3)
    numeric, category, _ = toy_split(10, seed=0)
    scores = predict(model, numeric, category)
    assert scores.shape == (10,)
    assert ((scores > 0) & (scores < 1)).all()


def test_it_learns_a_simple_pattern():
    model, history = train_mlp(toy_split(4000, 1), toy_split(1000, 2), n_categories=3, epochs=10)
    assert max(h["val_pr_auc"] for h in history) > 0.9


def test_training_is_repeatable_with_the_same_seed():
    runs = [
        train_mlp(toy_split(2000, 1), toy_split(500, 2), n_categories=3, epochs=3) for _ in range(2)
    ]
    numeric, category, _ = toy_split(100, 3)
    first, second = (predict(model, numeric, category) for model, _ in runs)
    assert np.array_equal(first, second)
