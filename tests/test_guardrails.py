"""The large-amount guardrail: never auto-approve beyond the model's experience."""

import pytest

from sentinel.model.guardrails import apply_guardrails, large_amount_threshold

THRESHOLD = 1500.0


def test_large_amount_is_never_auto_approved():
    assert apply_guardrails(5000.0, "approve", THRESHOLD) == ("investigate", "large_amount")


def test_exactly_the_threshold_is_not_large():
    # The rule says "above the threshold": exactly the threshold keeps the model's decision.
    assert apply_guardrails(THRESHOLD, "approve", THRESHOLD) == ("approve", None)


def test_just_above_the_threshold_fires():
    assert apply_guardrails(THRESHOLD + 0.01, "approve", THRESHOLD) == (
        "investigate",
        "large_amount",
    )


@pytest.mark.parametrize("zone", ["investigate", "block"])
def test_other_zones_are_never_changed(zone):
    assert apply_guardrails(10_000.0, zone, THRESHOLD) == (zone, None)


def test_small_amounts_pass_through():
    assert apply_guardrails(50.0, "approve", THRESHOLD) == ("approve", None)


def test_threshold_is_the_largest_fraud_rounded_up():
    assert large_amount_threshold([12.5, 980.0, 1376.0]) == 1500.0


def test_threshold_stays_strictly_above_a_round_maximum():
    assert large_amount_threshold([1500.0]) == 2000.0


def test_threshold_needs_at_least_one_fraud():
    with pytest.raises(ValueError):
        large_amount_threshold([])
