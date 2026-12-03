"""Write the gold-set fact sheet: one row per investigate case.

Facts come from code; the labels (expected_policies, expected_action, notes)
are filled in by a human from the policy manual. The script never overwrites
an existing file, so labels cannot be lost.

Usage:
    uv run python scripts/export_eval_facts.py
"""

import csv
import sqlite3
from datetime import datetime, timedelta

from sentinel.data_sources import HISTORY_DB_PATH, PROJECT_ROOT
from sentinel.storage.history import DECISIONS_TABLE, TABLE, TIME_COL, TIME_FORMAT

OUT_PATH = PROJECT_ROOT / "evals" / "gold_cases.csv"
FIELDS = [
    "trans_num", "time", "amount", "category", "online", "score",
    "n_30d", "avg_30d", "ratio_30d", "max_30d",
    "n_prev_1h", "min_prev_24h", "n_under_5_prev_24h",
    "expected_policies", "expected_action", "notes",
]


def amounts_before(conn: sqlite3.Connection, cc_num: int, end: datetime, span: timedelta) -> list[float]:
    """Amounts on this card in [end - span, end): strictly before the transaction."""
    rows = conn.execute(
        f"SELECT amt FROM {TABLE} WHERE cc_num = ? AND {TIME_COL} >= ? AND {TIME_COL} < ?",
        (cc_num, (end - span).strftime(TIME_FORMAT), end.strftime(TIME_FORMAT)),
    ).fetchall()
    return [row[0] for row in rows]


def main() -> None:
    if OUT_PATH.exists():
        raise SystemExit(f"{OUT_PATH} already exists: not overwriting the labels.")

    conn = sqlite3.connect(f"file:{HISTORY_DB_PATH}?mode=ro", uri=True)
    cases = conn.execute(
        f"SELECT d.trans_num, t.cc_num, t.{TIME_COL}, t.amt, t.category, d.score "
        f"FROM {DECISIONS_TABLE} d JOIN {TABLE} t ON d.trans_num = t.trans_num "
        f"WHERE d.zone = 'investigate' ORDER BY t.{TIME_COL}"
    ).fetchall()

    rows = []
    for trans_num, cc_num, time_text, amt, category, score in cases:
        when = datetime.strptime(time_text, TIME_FORMAT)
        month = amounts_before(conn, cc_num, when, timedelta(days=30))
        hour = amounts_before(conn, cc_num, when, timedelta(hours=1))
        day = amounts_before(conn, cc_num, when, timedelta(hours=24))
        avg = sum(month) / len(month) if month else None
        rows.append({
            "trans_num": trans_num,
            "time": time_text,
            "amount": f"{amt:.2f}",
            "category": category,
            "online": category.endswith("_net"),
            "score": f"{score:.3f}",
            "n_30d": len(month),
            "avg_30d": f"{avg:.2f}" if avg else "",
            "ratio_30d": f"{amt / avg:.1f}" if avg else "",
            "max_30d": f"{max(month):.2f}" if month else "",
            "n_prev_1h": len(hour),
            "min_prev_24h": f"{min(day):.2f}" if day else "",
            "n_under_5_prev_24h": sum(1 for a in day if a < 5),
        })
    conn.close()

    OUT_PATH.parent.mkdir(exist_ok=True)
    with OUT_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} cases to {OUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
