"""Write an eval fact sheet: one row per investigate case.

Facts come from code; the labels (expected_policies, expected_action, notes)
are filled in by a human from the policy manual. The script never overwrites
an existing file, so labels cannot be lost.

Usage:
    uv run python scripts/export_eval_facts.py                      # the gold set
    uv run python scripts/export_eval_facts.py --out evals/holdout_cases.csv --exclude evals/gold_cases.csv
"""

import argparse
import csv
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from sentinel.data_sources import HISTORY_DB_PATH, PROJECT_ROOT
from sentinel.storage.history import DECISIONS_TABLE, TABLE, TIME_COL, TIME_FORMAT

DEFAULT_OUT = PROJECT_ROOT / "evals" / "gold_cases.csv"
FIELDS = [
    "trans_num",
    "time",
    "amount",
    "category",
    "online",
    "score",
    "n_30d",
    "avg_30d",
    "ratio_30d",
    "max_30d",
    "n_prev_1h",
    "min_prev_24h",
    "n_under_5_prev_24h",
    "expected_policies",
    "expected_action",
    "notes",
]


def amounts_before(
    conn: sqlite3.Connection, cc_num: int, end: datetime, span: timedelta
) -> list[float]:
    """Amounts on this card in [end - span, end): strictly before the transaction."""
    rows = conn.execute(
        f"SELECT amt FROM {TABLE} WHERE cc_num = ? AND {TIME_COL} >= ? AND {TIME_COL} < ?",
        (cc_num, (end - span).strftime(TIME_FORMAT), end.strftime(TIME_FORMAT)),
    ).fetchall()
    return [row[0] for row in rows]


def known_cases(paths: list[Path]) -> set[str]:
    """trans_nums already in other case files: they are skipped."""
    seen = set()
    for path in paths:
        with path.open(newline="") as f:
            seen.update(row["trans_num"] for row in csv.DictReader(f))
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(description="Write an eval fact sheet.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="the file to write")
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="case files to skip")
    args = parser.parse_args()

    out_path = args.out.resolve()
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists: not overwriting the labels.")
    skip = known_cases(args.exclude)

    conn = sqlite3.connect(f"file:{HISTORY_DB_PATH}?mode=ro", uri=True)
    cases = conn.execute(
        f"SELECT d.trans_num, t.cc_num, t.{TIME_COL}, t.amt, t.category, d.score "
        f"FROM {DECISIONS_TABLE} d JOIN {TABLE} t ON d.trans_num = t.trans_num "
        f"WHERE d.zone = 'investigate' ORDER BY t.{TIME_COL}"
    ).fetchall()

    rows = []
    for trans_num, cc_num, time_text, amt, category, score in cases:
        if trans_num in skip:
            continue
        when = datetime.strptime(time_text, TIME_FORMAT)
        month = amounts_before(conn, cc_num, when, timedelta(days=30))
        hour = amounts_before(conn, cc_num, when, timedelta(hours=1))
        day = amounts_before(conn, cc_num, when, timedelta(hours=24))
        avg = sum(month) / len(month) if month else None
        rows.append(
            {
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
            }
        )
    conn.close()

    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Wrote {len(rows)} cases to {out_path.relative_to(PROJECT_ROOT)} ({len(skip)} known cases skipped)"
    )


if __name__ == "__main__":
    main()
