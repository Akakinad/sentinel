"""Channel 1: code hands the agent the met condition policies in full."""

from sentinel.agent.policy_checks import PolicyCheck, format_policy_context
from sentinel.rag.policies import Policy

POLICIES = [
    Policy("POL-003", "Unusual amount for the customer", "5 times the average.\nAction: HOLD."),
    Policy("POL-004", "High-value online purchase", "Online above 1,000 USD.\nAction: HOLD."),
    Policy("POL-008", "High-risk categories", "shopping_net, misc_net and grocery_pos."),
]
CHECKS = [
    PolicyCheck("POL-003", False, "amount is 1.2x the 30-day average (threshold 5x)"),
    PolicyCheck("POL-004", False, "online: True; amount 579.55 (threshold 1,000)"),
    PolicyCheck("POL-008", True, "category misc_net (high-risk: shopping_net, misc_net, ...)"),
]


def test_a_met_policy_comes_with_its_full_text_and_reason():
    context = format_policy_context(CHECKS, POLICIES)
    assert "- POL-008 High-risk categories" in context
    assert "Policy text: shopping_net, misc_net and grocery_pos." in context
    assert "Why it is met: category misc_net" in context


def test_an_unmet_policy_is_one_line_without_its_text():
    context = format_policy_context(CHECKS, POLICIES)
    assert "- POL-004 not met: online: True; amount 579.55 (threshold 1,000)" in context
    assert "Online above 1,000 USD" not in context


def test_policy_text_is_flattened_to_one_line():
    checks = [PolicyCheck("POL-003", True, "amount is 8.8x the 30-day average")]
    assert "Policy text: 5 times the average. Action: HOLD." in format_policy_context(
        checks, POLICIES
    )


def test_no_met_policy_says_none():
    assert "cite every one):\n- none" in format_policy_context(CHECKS[:2], POLICIES)
