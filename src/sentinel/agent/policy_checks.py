"""Exact, deterministic checks of the condition policies (POL-003 to POL-009).

The policy manual is vague in places. These constants are the written
definitions the gold set was labelled against: code decides which conditions
are met, and the agent explains them.
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from sentinel.agent.schema import CitedPolicy, Investigation
from sentinel.rag.policies import Policy
from sentinel.storage.history import TABLE, TIME_COL, TIME_FORMAT

RATIO_THRESHOLD = 5.0  # POL-003: 5x the 30-day average or more
HIGH_VALUE_ONLINE = 1000.0  # POL-004: online purchase above 1,000 USD
SIMILAR_SHARE = 0.8  # POL-004: an earlier purchase of at least 80% counts as "similar"
RAPID_PREVIOUS = 2  # POL-005: 2 earlier + this one = 3 within one hour
TEST_CHARGE_MAX = 5.0  # POL-006: a "very small" charge is under 5 USD
LARGE_PURCHASE = 200.0  # POL-006 and POL-007: "large" / "high-value" is above 200 USD
NIGHT_START, NIGHT_END = 22, 4  # POL-007: from 22:00:00 up to, not including, 04:00:00
HIGH_RISK_CATEGORIES = {"shopping_net", "misc_net", "grocery_pos"}  # POL-008


@dataclass(frozen=True)
class PolicyCheck:
    """The outcome of one policy's conditions for one transaction."""

    policy_id: str
    met: bool
    detail: str


def is_online(category: str) -> bool:
    """Online categories end in _net (shopping_net, misc_net, grocery_net)."""
    return category.endswith("_net")


def _amounts_before(
    conn: sqlite3.Connection, cc_num: int, end: datetime, span: timedelta
) -> list[float]:
    """Amounts on this card in [end - span, end): strictly before the transaction."""
    rows = conn.execute(
        f"SELECT amt FROM {TABLE} WHERE cc_num = ? AND {TIME_COL} >= ? AND {TIME_COL} < ?",
        (int(cc_num), (end - span).strftime(TIME_FORMAT), end.strftime(TIME_FORMAT)),
    ).fetchall()
    return [row[0] for row in rows]


def check_policies(conn: sqlite3.Connection, tx: dict) -> list[PolicyCheck]:
    """Check POL-003 to POL-009 for one transaction, with the numbers behind each."""
    when = pd.Timestamp(tx["trans_date_trans_time"]).to_pydatetime()
    amount = float(tx["amt"])
    category = tx["category"]
    online = is_online(category)

    month = _amounts_before(conn, tx["cc_num"], when, timedelta(days=30))
    hour = _amounts_before(conn, tx["cc_num"], when, timedelta(hours=1))
    day = _amounts_before(conn, tx["cc_num"], when, timedelta(hours=24))

    ratio = amount / (sum(month) / len(month)) if month else None
    similar = [a for a in month if a >= SIMILAR_SHARE * amount]
    small = [a for a in day if a < TEST_CHARGE_MAX]
    night = when.hour >= NIGHT_START or when.hour < NIGHT_END

    return [
        PolicyCheck(
            "POL-003",
            ratio is not None and ratio >= RATIO_THRESHOLD,
            f"amount is {ratio:.1f}x the 30-day average (threshold {RATIO_THRESHOLD:.0f}x)"
            if ratio is not None
            else "no purchases in the previous 30 days to compare with",
        ),
        PolicyCheck(
            "POL-004",
            online and amount > HIGH_VALUE_ONLINE and not similar,
            f"online: {online}; amount {amount:.2f} (threshold 1,000); "
            f"earlier purchases of at least 80% of it in 30 days: {len(similar)}",
        ),
        PolicyCheck(
            "POL-005",
            len(hour) >= RAPID_PREVIOUS,
            f"{len(hour)} earlier transactions in the previous hour "
            f"(3 or more including this one are needed)",
        ),
        PolicyCheck(
            "POL-006",
            bool(small) and amount > LARGE_PURCHASE,
            f"charges under 5 USD in the previous 24 hours: {len(small)}; "
            f"amount {amount:.2f} (large means above 200)",
        ),
        PolicyCheck(
            "POL-007",
            online and amount > LARGE_PURCHASE and night,
            f"online: {online}; amount {amount:.2f} (threshold 200); "
            f"time {when:%H:%M} (window 22:00 to 04:00)",
        ),
        PolicyCheck(
            "POL-008",
            category in HIGH_RISK_CATEGORIES,
            f"category {category} (high-risk: shopping_net, misc_net, grocery_pos)",
        ),
        PolicyCheck(
            "POL-009",
            not month,
            f"{len(month)} transactions in the previous 30 days",
        ),
    ]


def format_checks(checks: list[PolicyCheck]) -> str:
    """The checks as the agent sees them: one line per policy."""
    lines = ["Policy checks (computed by the system from the written definitions):"]
    for check in checks:
        status = "met" if check.met else "not met"
        lines.append(f"- {check.policy_id} {status}: {check.detail}")
    return "\n".join(lines)


def add_met_policies(
    output: Investigation, checks: list[PolicyCheck]
) -> tuple[Investigation, list[str]]:
    """Cite every met policy the LLM left out. Returns the output and the IDs code added."""
    cited = {p.policy_id for p in output.cited_policies}
    missing = [c for c in checks if c.met and c.policy_id not in cited]
    if not missing:
        return output, []
    added = [
        CitedPolicy(policy_id=c.policy_id, reason=f"Met by the system check: {c.detail}.")
        for c in missing
    ]
    updated = output.model_copy(update={"cited_policies": [*output.cited_policies, *added]})
    return updated, [c.policy_id for c in missing]


def drop_unmet_policies(
    output: Investigation, checks: list[PolicyCheck]
) -> tuple[Investigation, list[str]]:
    """Remove cited condition policies the checks mark as not met. Returns the output and the IDs removed."""
    unmet = {c.policy_id for c in checks if not c.met}
    removed = [p.policy_id for p in output.cited_policies if p.policy_id in unmet]
    if not removed:
        return output, []
    kept = [p for p in output.cited_policies if p.policy_id not in unmet]
    return output.model_copy(update={"cited_policies": kept}), removed


def align_citations(
    output: Investigation, checks: list[PolicyCheck]
) -> tuple[Investigation, list[str], list[str]]:
    """Make the citations match the checks. Returns the output, the IDs added, and the IDs removed."""
    output, removed = drop_unmet_policies(output, checks)
    output, added = add_met_policies(output, checks)
    return output, added, removed


def format_policy_context(checks: list[PolicyCheck], policies: list[Policy]) -> str:
    """Channel 1: met condition policies in full, with why they are met; unmet ones in one line."""
    by_id = {p.policy_id: p for p in policies}
    met = [c for c in checks if c.met]
    unmet = [c for c in checks if not c.met]
    lines = ["Policies decided by the system that apply (cite every one):"]
    if not met:
        lines.append("- none")
    for check in met:
        policy = by_id[check.policy_id]
        lines += [
            f"- {check.policy_id} {policy.title}",
            f"  Policy text: {' '.join(policy.text.split())}",
            f"  Why it is met: {check.detail}",
        ]
    lines.append(
        "Policies decided by the system that do not apply (do not cite; mention relevant ones in the summary):"
    )
    lines += [f"- {c.policy_id} not met: {c.detail}" for c in unmet]
    return "\n".join(lines)


def zone_checks(score: float, rule: str | None) -> list[PolicyCheck]:
    """POL-001 and POL-002, decided by why the case reached the investigator.

    The agent only investigates cases in the investigate zone, so POL-001 (automatic
    block) never applies. POL-002 applies when the score put the case there, not when a
    guardrail rule raised it from the approve zone.
    """
    in_band = rule is None
    return [
        PolicyCheck(
            "POL-001",
            False,
            f"not automatically blocked: score {score:.3f} is below the block threshold",
        ),
        PolicyCheck(
            "POL-002",
            in_band,
            f"score {score:.3f} is in the investigation band"
            if in_band
            else f"raised by guardrail rule {rule}; score {score:.3f} is below the investigation band",
        ),
    ]
