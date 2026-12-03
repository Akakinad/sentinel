"""Set the gold labels for one case in evals/gold_cases.csv.

Usage:
    uv run python scripts/set_label.py 3b7c2e06 "POL-003;POL-007;POL-008" HOLD
    uv run python scripts/set_label.py e985c1b0 "" APPROVE
    uv run python scripts/set_label.py c41ee8fa "POL-003;POL-007;POL-008" HOLD --notes "similar purchase rules out POL-004"
"""

import argparse
import csv

from sentinel.data_sources import PROJECT_ROOT

GOLD_PATH = PROJECT_ROOT / "evals" / "gold_cases.csv"
ACTIONS = {"APPROVE", "HOLD", "BLOCK"}
CONDITION_POLICIES = {f"POL-00{n}" for n in range(3, 10)}  # POL-003 ... POL-009


def main() -> None:
    parser = argparse.ArgumentParser(description="Set the gold labels for one case.")
    parser.add_argument("prefix", help="the first characters of the trans_num")
    parser.add_argument("policies", help='e.g. "POL-003;POL-007", or "" for none')
    parser.add_argument("action", help="APPROVE, HOLD or BLOCK")
    parser.add_argument("--notes", default="", help="optional remark")
    args = parser.parse_args()

    action = args.action.upper()
    if action not in ACTIONS:
        raise SystemExit(f"Unknown action {args.action!r}: use APPROVE, HOLD or BLOCK.")
    policies = [p.strip().upper() for p in args.policies.split(";") if p.strip()]
    unknown = set(policies) - CONDITION_POLICIES
    if unknown:
        raise SystemExit(f"Not a condition policy: {sorted(unknown)}. Use POL-003 to POL-009.")

    with GOLD_PATH.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    matches = [row for row in rows if row["trans_num"].startswith(args.prefix)]
    if len(matches) != 1:
        raise SystemExit(f"{len(matches)} rows start with {args.prefix!r}: need exactly 1.")

    row = matches[0]
    row["expected_policies"] = ";".join(sorted(policies))
    row["expected_action"] = action
    row["notes"] = args.notes

    with GOLD_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    labelled = sum(1 for r in rows if r["expected_action"])
    print(f"{row['trans_num'][:8]}  {row['expected_policies'] or '(none)'}  {action}   [{labelled}/{len(rows)} labelled]")


if __name__ == "__main__":
    main()
