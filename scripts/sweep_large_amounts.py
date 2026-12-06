"""How often would the model approve a very large purchase in real contexts?

Takes real transactions from the replay period, sets each amount to a large
value (changing nothing else), and counts the zones with and without the
large-amount guardrail.

Usage:
    uv run python scripts/sweep_large_amounts.py
    uv run python scripts/sweep_large_amounts.py --amount 2500 --sample 500
"""

import argparse
import sqlite3
from collections import Counter

from sentinel.data_sources import HISTORY_DB_PATH, MODEL_DIR
from sentinel.model.artifacts import load_model
from sentinel.model.thresholds import assign_zone
from sentinel.scoring import score_transaction
from sentinel.storage.history import COLUMNS, DECISIONS_TABLE, TABLE

CASE_COLUMNS = [c for c in COLUMNS if c != "is_fraud"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep a large amount over real contexts.")
    parser.add_argument("--amount", type=float, default=5000.0, help="the amount to test")
    parser.add_argument("--sample", type=int, default=300, help="how many transactions")
    args = parser.parse_args()

    booster, metadata = load_model(MODEL_DIR)
    conn = sqlite3.connect(f"file:{HISTORY_DB_PATH}?mode=ro", uri=True)
    rows = conn.execute(
        f"SELECT {', '.join('t.' + c for c in CASE_COLUMNS)} "
        f"FROM {DECISIONS_TABLE} d JOIN {TABLE} t ON d.trans_num = t.trans_num "
        f"ORDER BY d.trans_num LIMIT ?",
        (args.sample,),
    ).fetchall()

    model_zones, final_zones = Counter(), Counter()
    for row in rows:
        tx = dict(zip(CASE_COLUMNS, row, strict=True)) | {"amt": args.amount}
        result = score_transaction(conn, tx, booster, metadata)
        model_zone = assign_zone(
            result["score"], metadata["low_threshold"], metadata["high_threshold"]
        )
        model_zones[model_zone] += 1
        final_zones[result["zone"]] += 1
    conn.close()

    print(f"{len(rows)} real transactions, amount set to {args.amount:,.0f} USD")
    print(f"{'zone':12} {'model only':>10} {'with guardrail':>15}")
    for zone in ["approve", "investigate", "block"]:
        print(f"{zone:12} {model_zones[zone]:>10} {final_zones[zone]:>15}")


if __name__ == "__main__":
    main()
