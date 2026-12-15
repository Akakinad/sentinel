"""The agent's definition, and a version fingerprint computed from it.

Everything that shapes the agent's behaviour lives in one frozen AgentDefinition.
The investigator is built from it, and every report is stamped with its version:
the first 12 characters of a SHA-256 over the whole definition. Same definition,
same version; change anything in it, and the version changes.

The definition includes the source text of every .py file in this package, so a
change anywhere in the agent's code (prompt building, validation, citation fixes,
tools) changes the version. Files are read as text, never imported, so this
module never creates the LLM agent and imports without an API key.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from sentinel.agent.instructions import INSTRUCTIONS
from sentinel.agent.schema import Investigation
from sentinel.data_sources import POLICY_MANUAL_PATH

load_dotenv()

AGENT_DIR = Path(__file__).parent

TOOL_DESCRIPTIONS = {
    "get_customer_history": "The customer's purchases in the 30 days before this transaction.",
    "search_policies": (
        "Find procedural guidance: score bands, permitted customer information, "
        "customer contact and documentation. Condition policies are in the case."
    ),
}


def read_agent_sources(directory: Path = AGENT_DIR) -> dict[str, str]:
    """The source text of every .py file in the agent package, by file name."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(directory.glob("*.py"))}


@dataclass(frozen=True)
class AgentDefinition:
    """Everything that shapes the agent's behaviour, in one immutable object."""

    model: str
    instructions: str
    output_type: type[BaseModel]
    tool_descriptions: dict[str, str]
    retries: int
    agent_sources: dict[str, str]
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
                "agent_sources": self.agent_sources,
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
        agent_sources=read_agent_sources(),
        policy_manual=POLICY_MANUAL_PATH.read_text(encoding="utf-8"),
    )


AGENT = build_definition()
AGENT_VERSION = AGENT.version()
