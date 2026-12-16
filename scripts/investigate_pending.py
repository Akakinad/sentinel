"""Investigate every 'investigate' decision that has no stored report yet.

The API investigates cases as they arrive. Cases scored by scripts/replay.py
were never investigated; this worker works through that queue.

Usage:
    uv run python scripts/investigate_pending.py             # the whole queue
    uv run python scripts/investigate_pending.py --limit 1   # at most one case
"""

import argparse
import logging
import sqlite3

from sentinel.agent.investigator import MODEL_NAME, investigate
from sentinel.agent.tools import open_read_only
from sentinel.data_sources import HISTORY_DB_PATH, MODEL_DIR, POLICY_INDEX_DIR
from sentinel.model.artifacts import load_model
from sentinel.scoring import score_transaction
from sentinel.storage.history import (
    COLUMNS,
    DECISIONS_TABLE,
    TABLE,
    ensure_reports_table,
    pending_investigations,
    save_report,
)

logger = logging.getLogger("investigate_pending")

# Everything the agent may see about a transaction: never the fraud label.
CASE_COLUMNS = [c for c in COLUMNS if c != "is_fraud"]
SCORE_TOLERANCE = 1e-9


def load_case(conn: sqlite3.Connection, trans_num: str) -> tuple[dict, float]:
    """The stored transaction (without its label) and the score decided at the time."""
    cur = conn.execute(
        f"SELECT {', '.join(CASE_COLUMNS)} FROM {TABLE} WHERE trans_num = ?", (trans_num,)
    )
    row = cur.fetchone()
    if row is None:
        raise LookupError(f"transaction {trans_num} not found")
    tx = dict(zip(CASE_COLUMNS, row, strict=True))
    (stored_score,) = conn.execute(
        f"SELECT score FROM {DECISIONS_TABLE} WHERE trans_num = ?", (trans_num,)
    ).fetchone()
    return tx, stored_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--limit", type=int, default=None, help="investigate at most this many cases"
    )
    args = parser.parse_args()
    logging.basicConfig()

    booster, metadata = load_model(MODEL_DIR)

    write_conn = sqlite3.connect(HISTORY_DB_PATH)
    read_conn = open_read_only(HISTORY_DB_PATH)
    done, failed = 0, 0
    try:
        ensure_reports_table(write_conn)
        queue = pending_investigations(write_conn)[: args.limit]
        print(f"{len(queue)} case(s) to investigate with {MODEL_NAME}")

        for trans_num in queue:
            try:
                tx, stored_score = load_case(read_conn, trans_num)
                result = score_transaction(read_conn, tx, booster, metadata)
                if abs(result["score"] - stored_score) > SCORE_TOLERANCE:
                    raise ValueError(
                        f"rescored {result['score']:.6f} but decided on {stored_score:.6f}"
                    )
                report = investigate(
                    read_conn,
                    tx,
                    result["score"],
                    result["features"],
                    POLICY_INDEX_DIR,
                    rule=result["rule"],
                )
                with write_conn:
                    save_report(write_conn, trans_num, report.model_dump_json(), MODEL_NAME)
                done += 1
                print(f"  ok      {trans_num}  score {result['score']:.3f}")
            except Exception:  # one bad case must not stop the queue
                failed += 1
                logger.exception("Investigation failed for %s", trans_num)

        remaining = len(pending_investigations(write_conn))
        print(f"done: {done}, failed: {failed}, still pending: {remaining}")
    finally:
        read_conn.close()
        write_conn.close()


if __name__ == "__main__":
    main()
