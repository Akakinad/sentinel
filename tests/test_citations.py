"""Code aligns the LLM's citations with the policy checks: adds met, drops unmet."""

from sentinel.agent.policy_checks import (
    PolicyCheck,
    add_met_policies,
    align_citations,
    drop_unmet_policies,
)
from sentinel.agent.schema import CitedPolicy, Evidence, Investigation

CHECKS = [
    PolicyCheck("POL-003", True, "amount is 46.1x the 30-day average (threshold 5x)"),
    PolicyCheck("POL-005", False, "0 earlier transactions in the previous hour"),
    PolicyCheck("POL-008", True, "category misc_net (high-risk: shopping_net, misc_net, ...)"),
]


def llm_answer(*policy_ids: str) -> Investigation:
    """An LLM answer that cites the given policies."""
    return Investigation(
        recommended_action="HOLD",
        summary="Large purchase far above the customer's usual spending.",
        evidence=[Evidence(source="transaction", finding="Amount 2451.48 USD.")],
        cited_policies=[CitedPolicy(policy_id=p, reason="cited by the LLM") for p in policy_ids],
        confidence="high",
    )


def ids(output: Investigation) -> list[str]:
    return [p.policy_id for p in output.cited_policies]


# add_met_policies


def test_adds_a_met_policy_the_llm_forgot():
    output, added = add_met_policies(llm_answer("POL-003"), CHECKS)
    assert added == ["POL-008"]
    assert ids(output) == ["POL-003", "POL-008"]
    assert "category misc_net" in output.cited_policies[1].reason


def test_changes_nothing_when_all_met_policies_are_cited():
    original = llm_answer("POL-003", "POL-008")
    output, added = add_met_policies(original, CHECKS)
    assert added == []
    assert output == original


def test_never_adds_a_policy_that_is_not_met():
    output, _ = add_met_policies(llm_answer("POL-003"), CHECKS)
    assert "POL-005" not in ids(output)


def test_keeps_the_llms_own_citations_first_and_unchanged():
    output, _ = add_met_policies(llm_answer("POL-003"), CHECKS)
    assert output.cited_policies[0] == CitedPolicy(policy_id="POL-003", reason="cited by the LLM")


# drop_unmet_policies


def test_drops_a_cited_policy_that_is_not_met():
    output, removed = drop_unmet_policies(llm_answer("POL-002", "POL-005"), CHECKS)
    assert removed == ["POL-005"]
    assert ids(output) == ["POL-002"]


def test_never_drops_a_procedural_policy():
    output, removed = drop_unmet_policies(llm_answer("POL-002"), CHECKS)
    assert removed == []
    assert ids(output) == ["POL-002"]


def test_dropping_may_leave_no_citations():
    output, removed = drop_unmet_policies(llm_answer("POL-005"), CHECKS)
    assert removed == ["POL-005"]
    assert ids(output) == []


# align_citations


def test_align_drops_unmet_and_adds_met():
    output, added, removed = align_citations(llm_answer("POL-003", "POL-005"), CHECKS)
    assert ids(output) == ["POL-003", "POL-008"]
    assert added == ["POL-008"]
    assert removed == ["POL-005"]


def test_align_leaves_a_correct_answer_alone():
    original = llm_answer("POL-002", "POL-003", "POL-008")
    output, added, removed = align_citations(original, CHECKS)
    assert (added, removed) == ([], [])
    assert output == original
