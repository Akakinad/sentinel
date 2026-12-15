"""The investigation report: the contract the agent's answer must fit."""

from typing import Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """One factual observation and where it came from."""

    source: Literal["transaction", "customer_history", "policy"]
    finding: str = Field(description="One factual observation, with numbers where possible.")


class CitedPolicy(BaseModel):
    """A policy the recommendation relies on."""

    policy_id: str = Field(pattern=r"^POL-\d{3}$", description="Exact ID, e.g. POL-003.")
    reason: str = Field(description="How this policy's conditions are met in this case.")


class Investigation(BaseModel):
    """What the LLM must return: its judgement, never facts we already have."""

    recommended_action: Literal["APPROVE", "HOLD", "BLOCK"]
    summary: str = Field(
        max_length=600,
        description=(
            "Two or three sentences for the analyst, including any policies checked and ruled out."
        ),
    )
    evidence: list[Evidence] = Field(min_length=1)
    cited_policies: list[CitedPolicy] = Field(
        min_length=1,
        description=(
            "Every condition policy that the policy checks mark as met, plus any "
            "procedural policy the recommendation relies on (e.g. POL-002). Do not "
            "list policies marked not met; mention relevant ones in the summary. The "
            "policy checks are computed by the system and are authoritative."
        ),
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description=(
            "high: every condition behind the action is shown directly by the evidence. "
            "medium: the action rests partly on judgement. "
            "low: important evidence is missing."
        ),
    )


class Search(BaseModel):
    """One policy search the agent made, and the policy IDs it got back, in rank order."""

    query: str
    results: list[str]


class RiskReport(Investigation):
    """The final report: the LLM's investigation plus facts from our own system."""

    transaction_id: str
    risk_score: float = Field(ge=0, le=1)
    model: str
    # Fingerprint of the AgentDefinition that produced this report; None for old reports.
    agent_version: str | None = None
    # Met policies the LLM forgot to cite, added by code (see add_met_policies).
    system_added_policies: list[str] = Field(default_factory=list)
    # Cited condition policies the checks mark as not met, removed by code.
    system_removed_policies: list[str] = Field(default_factory=list)
    # Unlike Investigation (the LLM must cite at least one), a final report may cite none:
    # code removes every unmet citation, and "no policy conditions met" is an honest result.
    cited_policies: list[CitedPolicy]
    # Every policy search the agent made in this investigation: an audit trail (POL-012).
    searches: list[Search] = Field(default_factory=list)
