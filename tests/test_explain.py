"""SHAP explanations: shares add up, the deciding feature leads, values are JSON-safe."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from sentinel.model.explain import explain


@pytest.fixture(scope="module")
def booster() -> lgb.Booster:
    """A tiny model where only `signal` decides the label."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"signal": rng.normal(size=500), "noise": rng.normal(size=500)})
    labels = (frame["signal"] > 0.5).astype(int)
    params = {"objective": "binary", "verbose": -1, "seed": 0, "num_threads": 1}
    return lgb.train(params, lgb.Dataset(frame, labels), num_boost_round=20)


def test_base_and_shares_add_up_to_the_raw_score(booster):
    row = pd.DataFrame({"signal": [2.0], "noise": [0.1]})
    base, shares = explain(booster, row, top=2)
    raw = booster.predict(row, raw_score=True)[0]
    assert base + sum(s["shap"] for s in shares) == pytest.approx(raw, abs=1e-3)


def test_the_deciding_feature_comes_first(booster):
    _, shares = explain(booster, pd.DataFrame({"signal": [2.0], "noise": [0.1]}))
    assert shares[0]["feature"] == "signal"
    assert shares[0]["shap"] > 0  # pushes toward the positive class


def test_top_limits_the_list_strongest_first(booster):
    _, shares = explain(booster, pd.DataFrame({"signal": [2.0], "noise": [0.1]}), top=1)
    assert len(shares) == 1


def test_a_missing_value_becomes_none(booster):
    _, shares = explain(booster, pd.DataFrame({"signal": [2.0], "noise": [np.nan]}))
    assert {s["feature"]: s["value"] for s in shares}["noise"] is None
