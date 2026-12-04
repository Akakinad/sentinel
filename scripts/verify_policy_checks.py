"""Check that the coded policy definitions reproduce the human gold labels.

No LLM involved: for every gold case, the policies the code finds met must be
exactly the policies the human labelled.

Usage:
    uv run python scripts/verify_policy_checks.py
"""

import csv
import sqlite3

from sentinel.agent.policy_checks import check_policies
from sentinel.data_sources import HISTORY_DB_PATH, PROJECT_ROOT
from sentinel.storage.history import TABLE, TIME_COL

GOLD_PATH = PROJECT_ROOT / "evals" / "gold_cases.csv"


def main() -> None:
    conn = sqlite3.connect(f"file:{HISTORY_DB_PATH}?mode=ro", uri=True)
    with GOLD_PATH.open(newline="") as f:
        gold = list(csv.DictReader(f))

    agree = 0
    for row in gold:
        cur = conn.execute(
            f"SELECT trans_num, cc_num, {TIME_COL}, amt, category FROM {TABLE} WHERE trans_num = ?",
            (row["trans_num"],),
        )
        tx = dict(zip([d[0] for d in cur.description], cur.fetchone()))
        found = {c.policy_id for c in check_policies(conn, tx) if c.met}
        expected = set(filter(None, row["expected_policies"].split(";")))
        if found == expected:
            agree += 1
            print(f"  ok  {row['trans_num'][:8]}  {', '.join(sorted(found)) or '(none)'}")
        else:
            print(f"  XX  {row['trans_num'][:8]}  code {sorted(found)}  vs  label {sorted(expected)}")
    conn.close()
    print(f"\n{agree}/{len(gold)} cases agree")


if __name__ == "__main__":
    main()
