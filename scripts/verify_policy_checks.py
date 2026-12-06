"""Check that the coded policy definitions reproduce the human labels.

No LLM involved: for every case, the policies the code finds met must be
exactly the policies the human labelled.

Usage:
    uv run python scripts/verify_policy_checks.py                                  # gold set
    uv run python scripts/verify_policy_checks.py --file evals/holdout_cases.csv   # held-out set
"""

import argparse
import csv
import sqlite3
from pathlib import Path

from sentinel.agent.policy_checks import check_policies
from sentinel.data_sources import HISTORY_DB_PATH, PROJECT_ROOT
from sentinel.storage.history import TABLE, TIME_COL

DEFAULT_FILE = PROJECT_ROOT / "evals" / "gold_cases.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the coded policy checks.")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE, help="the labelled case file")
    args = parser.parse_args()

    conn = sqlite3.connect(f"file:{HISTORY_DB_PATH}?mode=ro", uri=True)
    with args.file.open(newline="") as f:
        cases = list(csv.DictReader(f))

    agree = 0
    for row in cases:
        cur = conn.execute(
            f"SELECT trans_num, cc_num, {TIME_COL}, amt, category FROM {TABLE} WHERE trans_num = ?",
            (row["trans_num"],),
        )
        tx = dict(zip([d[0] for d in cur.description], cur.fetchone(), strict=True))
        found = {c.policy_id for c in check_policies(conn, tx) if c.met}
        expected = set(filter(None, row["expected_policies"].split(";")))
        if found == expected:
            agree += 1
            print(f"  ok  {row['trans_num'][:8]}  {', '.join(sorted(found)) or '(none)'}")
        else:
            print(
                f"  XX  {row['trans_num'][:8]}  code {sorted(found)}  vs  label {sorted(expected)}"
            )
    conn.close()
    print(f"\n{agree}/{len(cases)} cases agree")


if __name__ == "__main__":
    main()
