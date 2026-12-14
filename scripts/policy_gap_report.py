"""Measure the model-vs-policy gap: auto-approved transactions a review policy says to check.

Runs the coded policy checks over every replayed decision the system approved and counts,
per policy, how many approvals meet it and how many of those were fraud. No LLM is called.

Usage:
    uv run python scripts/policy_gap_report.py
"""

from sentinel.agent.policy_checks import check_policies
from sentinel.agent.tools import open_read_only
from sentinel.data_sources import HISTORY_DB_PATH
from sentinel.storage.history import COLUMNS, DECISIONS_TABLE, TABLE

# Policies whose recommended action in the manual is HOLD or BLOCK (POL-008/009 are signals only).
REVIEW_POLICIES = ["POL-003", "POL-004", "POL-005", "POL-006", "POL-007"]


def load_approvals(conn) -> list[dict]:
    """Every transaction whose final decision was approve, with its fraud label."""
    columns = ", ".join(f"t.{c}" for c in COLUMNS)
    rows = conn.execute(
        f"SELECT {columns} FROM {DECISIONS_TABLE} d "
        f"JOIN {TABLE} t ON t.trans_num = d.trans_num WHERE d.zone = 'approve'"
    ).fetchall()
    return [dict(zip(COLUMNS, row, strict=True)) for row in rows]


def main() -> None:
    conn = open_read_only(HISTORY_DB_PATH)
    try:
        approvals = load_approvals(conn)
        hits = dict.fromkeys(REVIEW_POLICIES, 0)
        frauds = dict.fromkeys(REVIEW_POLICIES, 0)
        any_hits = any_frauds = 0
        for tx in approvals:
            met = {c.policy_id for c in check_policies(conn, tx) if c.met} & set(REVIEW_POLICIES)
            for policy in met:
                hits[policy] += 1
                frauds[policy] += int(tx["is_fraud"])
            if met:
                any_hits += 1
                any_frauds += int(tx["is_fraud"])
    finally:
        conn.close()

    total = len(approvals)
    total_frauds = sum(int(tx["is_fraud"]) for tx in approvals)
    print(
        f"Auto-approved decisions: {total:,}, of which fraud: {total_frauds} "
        f"({total_frauds / total:.2%})\n"
    )
    print(
        f"{'policy':8}  {'approvals meeting it':>20}  {'share':>6}  {'fraud':>5}  {'fraud rate':>10}"
    )
    for policy in [*REVIEW_POLICIES, "any"]:
        n = any_hits if policy == "any" else hits[policy]
        f = any_frauds if policy == "any" else frauds[policy]
        rate = f"{f / n:.1%}" if n else "-"
        print(f"{policy:8}  {n:>20,}  {n / total:>6.1%}  {f:>5}  {rate:>10}")
    print(
        f"\nA guardrail on these policies would send {any_hits:,} more approvals to review "
        f"and catch {any_frauds} of the {total_frauds} frauds the system approved."
    )


if __name__ == "__main__":
    main()
