"""The investigator agent: instructions + tools + schema, wired together."""

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pydantic_ai import Agent, ModelRetry, RunContext

from sentinel.agent.instructions import INSTRUCTIONS
from sentinel.agent.policy_checks import check_policies, format_checks
from sentinel.agent.schema import Investigation, RiskReport
from sentinel.agent.tools import clean_merchant, customer_history_summary, policy_search
from sentinel.data_sources import POLICY_MANUAL_PATH
from sentinel.rag.policies import load_policies

load_dotenv()
MODEL_NAME = os.environ.get("SENTINEL_MODEL", "gpt-6-luna")
KNOWN_POLICY_IDS = {p.policy_id for p in load_policies(POLICY_MANUAL_PATH)}


@dataclass
class CaseContext:
    """Dependencies only our code provides; the LLM never sees or chooses them."""

    conn: sqlite3.Connection
    index_dir: Path
    cc_num: int
    transaction_time: str


investigator = Agent(
    f"openai-responses:{MODEL_NAME}",
    deps_type=CaseContext,
    output_type=Investigation,
    instructions=INSTRUCTIONS,
    retries=2,
)


@investigator.tool
def get_customer_history(ctx: RunContext[CaseContext]) -> dict:
    """The customer's purchases in the 30 days before this transaction."""
    return customer_history_summary(ctx.deps.conn, ctx.deps.cc_num, ctx.deps.transaction_time)


@investigator.tool
def search_policies(ctx: RunContext[CaseContext], description: str) -> list[dict]:
    """Find candidate policies for a short description of what is unusual."""
    return policy_search(description, ctx.deps.index_dir)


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


def _to_report(output: Investigation, tx: dict, score: float) -> RiskReport:
    """Add our own facts to the LLM's investigation."""
    return RiskReport(
        **output.model_dump(),
        transaction_id=tx["trans_num"],
        risk_score=score,
        model=MODEL_NAME,
    )


def investigate(
    conn: sqlite3.Connection, tx: dict, score: float, features: dict, index_dir: Path
) -> RiskReport:
    """Run the agent on one case (scripts)."""
    result = investigator.run_sync(
        case_prompt(conn, tx, score, features), deps=_case_context(conn, tx, index_dir)
    )
    return _to_report(result.output, tx, score)


async def ainvestigate(
    conn: sqlite3.Connection, tx: dict, score: float, features: dict, index_dir: Path
) -> RiskReport:
    """Run the agent on one case (notebooks and the async API)."""
    result = await investigator.run(
        case_prompt(conn, tx, score, features), deps=_case_context(conn, tx, index_dir)
    )
    return _to_report(result.output, tx, score)


def case_prompt(conn: sqlite3.Connection, tx: dict, score: float, features: dict) -> str:
    """What the agent receives: the case facts plus the computed policy checks."""
    return describe_case(tx, score, features) + "\n\n" + format_checks(check_policies(conn, tx))
