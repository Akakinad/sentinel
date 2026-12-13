"""The agent version: a deterministic fingerprint of the whole AgentDefinition."""

import dataclasses
import re

import pytest

from sentinel.agent.schema import RiskReport
from sentinel.agent.version import AGENT, AGENT_VERSION, build_definition


def test_version_is_12_hex_characters():
    assert re.fullmatch(r"[0-9a-f]{12}", AGENT_VERSION)


def test_version_is_deterministic():
    assert build_definition().version() == AGENT_VERSION


@pytest.mark.parametrize(
    "change",
    [
        {"instructions": AGENT.instructions + " "},
        {"model": "another-model"},
        {"retries": AGENT.retries + 1},
        {"tool_descriptions": {**AGENT.tool_descriptions, "search_policies": "changed"}},
        {"policy_manual": AGENT.policy_manual + "\n"},
        {
            "agent_sources": {
                **AGENT.agent_sources,
                "investigator.py": AGENT.agent_sources["investigator.py"] + "\n# changed",
            }
        },
    ],
    ids=[
        "instructions",
        "model",
        "retries",
        "tool_descriptions",
        "policy_manual",
        "investigator_source",
    ],
)
def test_any_change_gives_a_new_version(change):
    assert dataclasses.replace(AGENT, **change).version() != AGENT_VERSION


def test_every_agent_file_is_covered():
    expected = {"instructions.py", "investigator.py", "policy_checks.py", "schema.py", "tools.py"}
    assert expected <= set(AGENT.agent_sources)


def test_definition_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        AGENT.model = "another-model"


def test_old_reports_without_a_version_still_load():
    old = RiskReport(
        recommended_action="HOLD",
        summary="A report saved before agent versions existed.",
        evidence=[{"source": "transaction", "finding": "Amount 2451.48 USD."}],
        cited_policies=[{"policy_id": "POL-003", "reason": "46.1x the 30-day average."}],
        confidence="high",
        transaction_id="old-1",
        risk_score=0.0073,
        model="gpt-6-luna",
    )
    assert old.agent_version is None
