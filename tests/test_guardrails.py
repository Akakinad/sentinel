"""The large-amount guardrail: never auto-approve beyond the model's experience."""

import pytest

from sentinel.model.guardrails import LARGE_AMOUNT, apply_guardrails


def test_large_amount_is_never_auto_approved():
    assert apply_guardrails(5000.0, "approve") == ("investigate", "large_amount")


def test_exactly_the_threshold_is_not_large():
    # The rule says "above 1,500": exactly 1,500 keeps the model's decision.
    assert apply_guardrails(LARGE_AMOUNT, "approve") == ("approve", None)


def test_just_above_the_threshold_fires():
    assert apply_guardrails(LARGE_AMOUNT + 0.01, "approve") == ("investigate", "large_amount")


@pytest.mark.parametrize("zone", ["investigate", "block"])
def test_other_zones_are_never_changed(zone):
    assert apply_guardrails(10_000.0, zone) == (zone, None)


def test_small_amounts_pass_through():
    assert apply_guardrails(50.0, "approve") == ("approve", None)
