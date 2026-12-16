"""Channel 1b: code decides POL-001 and POL-002 from why the case was investigated."""

from sentinel.agent.policy_checks import zone_checks


def met(checks) -> dict[str, bool]:
    return {c.policy_id: c.met for c in checks}


def test_a_case_from_the_score_band_meets_pol_002():
    assert met(zone_checks(0.437, None)) == {"POL-001": False, "POL-002": True}


def test_a_case_raised_by_the_guardrail_does_not_meet_pol_002():
    checks = zone_checks(0.0073, "large_amount")
    assert met(checks) == {"POL-001": False, "POL-002": False}
    assert "raised by guardrail rule large_amount" in checks[1].detail


def test_pol_001_never_applies_to_an_investigated_case():
    assert not any(c.met for c in zone_checks(0.6, None) if c.policy_id == "POL-001")
