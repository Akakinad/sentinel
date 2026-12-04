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
            "Two or three sentences for the analyst, including any policies "
            "checked and ruled out."
        ),
    )
    evidence: list[Evidence] = Field(min_length=1)
    cited_policies: list[CitedPolicy] = Field(
        min_length=1,
        description=(
            "Only policies whose conditions are met by this transaction and that "
            "support the recommended action. Do not list policies that were checked "
            "and ruled out; mention those in the summary instead. If no condition "
            "policy is met, cite POL-002 (the investigation band)."
        ),
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description=(
            "high: every condition behind the action is shown directly by the evidence. "
            "medium: the action rests partly on judgement. "
            "low: important evidence is missing."
        ),
    )


class RiskReport(Investigation):
    """The final report: the LLM's investigation plus facts from our own system."""

    transaction_id: str
    risk_score: float = Field(ge=0, le=1)
    model: str
