"""The decisions table: the rule-column migration on an existing database."""

import sqlite3

from sentinel.storage.history import DECISIONS_TABLE, ensure_decisions_table, record_decision

OLD_SCHEMA = f"""
    CREATE TABLE {DECISIONS_TABLE} (
        trans_num TEXT PRIMARY KEY,
        cc_num INTEGER NOT NULL,
        trans_date_trans_time TEXT NOT NULL,
        amt REAL NOT NULL,
        score REAL NOT NULL,
        zone TEXT NOT NULL CHECK (zone IN ('approve', 'investigate', 'block')),
        scored_at TEXT NOT NULL
    )
"""


def test_migration_adds_rule_and_keeps_old_rows(tmp_path):
    conn = sqlite3.connect(tmp_path / "history.db")
    conn.execute(OLD_SCHEMA)
    conn.execute(
        f"INSERT INTO {DECISIONS_TABLE} VALUES "
        "('old-1', 1, '2020-07-01 10:00:00', 20.0, 0.001, 'approve', '2026-12-01 10:00:00')"
    )
    conn.commit()

    ensure_decisions_table(conn)
    ensure_decisions_table(conn)  # a second run must be harmless

    columns = {row[1] for row in conn.execute(f"PRAGMA table_info({DECISIONS_TABLE})")}
    assert "rule" in columns
    rows = conn.execute(f"SELECT trans_num, rule FROM {DECISIONS_TABLE}").fetchall()
    assert rows == [("old-1", None)]
    conn.close()


def test_record_decision_stores_the_rule(tmp_path, make_tx):
    conn = sqlite3.connect(tmp_path / "history.db")
    ensure_decisions_table(conn)

    record_decision(
        conn, make_tx("2020-07-03 12:00:00", 5000.0), 0.0001, "investigate", "large_amount"
    )
    conn.commit()

    rule = conn.execute(f"SELECT rule FROM {DECISIONS_TABLE}").fetchone()[0]
    assert rule == "large_amount"
    conn.close()
