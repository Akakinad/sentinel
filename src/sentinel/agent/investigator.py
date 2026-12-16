"""The investigator agent, built from its AgentDefinition (see agent/version.py).

Policies reach the agent through two channels. Policies decided by code, the zone
policies (POL-001, POL-002) and the condition policies (POL-003 to POL-009), are put
into the prompt in full when they apply. Procedural guidance (POL-010 to POL-012) is
found by search.
"""

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pydantic_ai import Agent, ModelRetry, RunContext

from sentinel.agent.policy_checks import (
    PolicyCheck,
    align_citations,
    check_policies,
    format_policy_context,
    zone_checks,
)
from sentinel.agent.schema import Investigation, RiskReport, Search
from sentinel.agent.tools import clean_merchant, customer_history_summary, policy_search
from sentinel.agent.version import AGENT, AGENT_VERSION
from sentinel.data_sources import POLICY_MANUAL_PATH
from sentinel.rag.policies import load_policies

load_dotenv()
MODEL_NAME = AGENT.model
POLICIES = load_policies(POLICY_MANUAL_PATH)
KNOWN_POLICY_IDS = {p.policy_id for p in POLICIES}
DECIDED_POLICIES = {f"POL-00{n}" for n in range(1, 10)}  # zone and condition checks
SEARCHABLE_POLICIES = KNOWN_POLICY_IDS - DECIDED_POLICIES  # found by search
SEARCH_RESULTS = 3
REQUEST_TIMEOUT_SECONDS = 120  # a hung OpenAI request fails instead of blocking forever


@dataclass
class CaseContext:
    """Dependencies only our code provides; the LLM never sees or chooses them."""

    conn: sqlite3.Connection
    index_dir: Path
    cc_num: int
    transaction_time: str
    searches: list[Search] = field(default_factory=list)  # filled by the search tool


investigator = Agent(
    f"openai-responses:{AGENT.model}",
    deps_type=CaseContext,
    output_type=AGENT.output_type,
    instructions=AGENT.instructions,
    retries=AGENT.retries,
    defer_model_check=True,  # create the OpenAI client at the first run, not at import
    model_settings={"timeout": REQUEST_TIMEOUT_SECONDS},
)


@investigator.tool(description=AGENT.tool_descriptions["get_customer_history"])
def get_customer_history(ctx: RunContext[CaseContext]) -> dict:
    return customer_history_summary(ctx.deps.conn, ctx.deps.cc_num, ctx.deps.transaction_time)


@investigator.tool(description=AGENT.tool_descriptions["search_policies"])
def search_policies(ctx: RunContext[CaseContext], description: str) -> list[dict]:
    ranked = policy_search(description, ctx.deps.index_dir, k=len(POLICIES))
    results = [r for r in ranked if r["policy_id"] in SEARCHABLE_POLICIES][:SEARCH_RESULTS]
    ctx.deps.searches.append(Search(query=description, results=[r["policy_id"] for r in results]))
    return results


@investigator.output_validator
def cited_policies_exist(ctx: RunContext[CaseContext], output: Investigation) -> Investigation:
    """Reject invented policy IDs and ask the model to try again."""
    unknown = {p.policy_id for p in output.cited_policies} - KNOWN_POLICY_IDS
    if unknown:
        raise ModelRetry(f"Policy IDs {sorted(unknown)} do not exist. Cite only real policies.")
    return output


def describe_case(tx: dict, score: float, features: dict) -> str:
    """The case as the agent first sees it: facts only, with numbers."""
    ratio = features["amt_ratio_30d"]
    ratio_text = (
        "unknown (no purchases in the previous 30 days)" if pd.isna(ratio) else f"{ratio:.1f}x"
    )
    return "\n".join(
        [
            "Transaction under investigation:",
            f"- time: {tx['trans_date_trans_time']}",
            f"- amount: {float(tx['amt']):.2f} USD",
            f"- category: {tx['category']}",
            f"- merchant: {clean_merchant(tx['merchant'])}",
            f"- model fraud score: {score:.3f}",
            f"- amount compared with 30-day average: {ratio_text}",
            f"- purchases on this card in the previous hour: {int(features['tx_count_1h'])}",
            f"- purchases on this card in the previous 24 hours: {int(features['tx_count_24h'])}",
        ]
    )


def _case_context(conn: sqlite3.Connection, tx: dict, index_dir: Path) -> CaseContext:
    """Build the dependencies for one case."""
    return CaseContext(conn, index_dir, int(tx["cc_num"]), str(tx["trans_date_trans_time"]))


def _to_report(
    output: Investigation,
    tx: dict,
    score: float,
    checks: list[PolicyCheck],
    searches: list[Search],
) -> RiskReport:
    """Align the LLM's citations with the policy checks, then add our own facts."""
    output, added, removed = align_citations(output, checks)
    return RiskReport(
        **output.model_dump(),
        transaction_id=tx["trans_num"],
        risk_score=score,
        model=MODEL_NAME,
        agent_version=AGENT_VERSION,
        system_added_policies=added,
        system_removed_policies=removed,
        searches=searches,
    )


def investigate(
    conn: sqlite3.Connection,
    tx: dict,
    score: float,
    features: dict,
    index_dir: Path,
    rule: str | None = None,
) -> RiskReport:
    """Run the agent on one case (scripts)."""
    checks = check_policies(conn, tx) + zone_checks(score, rule)
    deps = _case_context(conn, tx, index_dir)
    result = investigator.run_sync(case_prompt(tx, score, features, checks), deps=deps)
    return _to_report(result.output, tx, score, checks, deps.searches)


async def ainvestigate(
    conn: sqlite3.Connection,
    tx: dict,
    score: float,
    features: dict,
    index_dir: Path,
    rule: str | None = None,
) -> RiskReport:
    """Run the agent on one case (notebooks and the async API)."""
    checks = check_policies(conn, tx) + zone_checks(score, rule)
    deps = _case_context(conn, tx, index_dir)
    result = await investigator.run(case_prompt(tx, score, features, checks), deps=deps)
    return _to_report(result.output, tx, score, checks, deps.searches)


def case_prompt(tx: dict, score: float, features: dict, checks: list[PolicyCheck]) -> str:
    """What the agent receives: the case facts plus the policy context (channel 1)."""
    return describe_case(tx, score, features) + "\n\n" + format_policy_context(checks, POLICIES)
