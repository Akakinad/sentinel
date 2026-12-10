"""The agent's definition, and a version fingerprint computed from it.

Everything that shapes the agent's behaviour lives in one frozen AgentDefinition.
The investigator is built from it, and every report is stamped with its version:
the first 12 characters of a SHA-256 over the whole definition. Same definition,
same version; change anything in it, and the version changes.

This module never creates the LLM agent, so it imports without an API key.
"""

import hashlib
import inspect
import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from pydantic import BaseModel

from sentinel.agent import policy_checks
from sentinel.agent.instructions import INSTRUCTIONS
from sentinel.agent.schema import Investigation
from sentinel.data_sources import POLICY_MANUAL_PATH

load_dotenv()

TOOL_DESCRIPTIONS = {
    "get_customer_history": "The customer's purchases in the 30 days before this transaction.",
    "search_policies": "Find candidate policies for a short description of what is unusual.",
}


@dataclass(frozen=True)
class AgentDefinition:
    """Everything that shapes the agent's behaviour, in one immutable object."""

    model: str
    instructions: str
    output_type: type[BaseModel]
    tool_descriptions: dict[str, str]
    retries: int
    policy_checks_source: str
    policy_manual: str

    def payload(self) -> str:
        """The normalized form that is hashed: sorted JSON, so field order cannot matter."""
        return json.dumps(
            {
                "model": self.model,
                "instructions": self.instructions,
                "output_schema": self.output_type.model_json_schema(),
                "tool_descriptions": self.tool_descriptions,
                "retries": self.retries,
                "policy_checks_source": self.policy_checks_source,
                "policy_manual": self.policy_manual,
            },
            sort_keys=True,
            ensure_ascii=False,
        )

    def version(self) -> str:
        """The fingerprint: a short SHA-256 of the payload."""
        return hashlib.sha256(self.payload().encode("utf-8")).hexdigest()[:12]


def build_definition() -> AgentDefinition:
    """The definition of the investigator as it runs today, from the real sources."""
    return AgentDefinition(
        model=os.environ.get("SENTINEL_MODEL", "gpt-6-luna"),
        instructions=INSTRUCTIONS,
        output_type=Investigation,
        tool_descriptions=TOOL_DESCRIPTIONS,
        retries=2,
        policy_checks_source=inspect.getsource(policy_checks),
        policy_manual=POLICY_MANUAL_PATH.read_text(encoding="utf-8"),
    )


AGENT = build_definition()
AGENT_VERSION = AGENT.version()
