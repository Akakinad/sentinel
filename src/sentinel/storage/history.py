"""Transaction history database (SQLite): seeded once, then grown by the replay."""

import sqlite3
from pathlib import Path

import pandas as pd

TABLE = "transactions"
TIME_COL = "trans_date_trans_time"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # text that sorts in time order

# Only what scoring and the agent need; personal fields stay out.
COLUMNS = [
    "trans_num",
    "cc_num",
    TIME_COL,
    "amt",
    "category",
    "merchant",
    "city_pop",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
    "is_fraud",
]


def create_history_db(df: pd.DataFrame, db_path: Path, before: str) -> int:
    """Create a fresh database with every transaction before `before`.

    Returns the number of rows written.
    """
    times = pd.to_datetime(df[TIME_COL])
    history = df.loc[times < before, COLUMNS].copy()
    history[TIME_COL] = pd.to_datetime(history[TIME_COL]).dt.strftime(TIME_FORMAT)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        history.to_sql(TABLE, conn, index=False)
        conn.execute(f"CREATE UNIQUE INDEX idx_trans_num ON {TABLE} (trans_num)")
        conn.execute(f"CREATE INDEX idx_customer_time ON {TABLE} (cc_num, {TIME_COL})")
        conn.commit()
    finally:
        conn.close()
    return len(history)


def _plain(value):
    """Convert numpy numbers to plain Python values that SQLite accepts."""
    return value.item() if hasattr(value, "item") else value


def fetch_customer_history(
    conn: sqlite3.Connection, cc_num: int, before, days: int = 30
) -> pd.DataFrame:
    """Return the customer's transactions in the `days` before `before`.

    `before` itself is excluded, matching closed="left" in the features.
    """
    end = pd.Timestamp(before)
    start = end - pd.Timedelta(days=days)
    query = (
        f"SELECT * FROM {TABLE} "
        f"WHERE cc_num = ? AND {TIME_COL} >= ? AND {TIME_COL} < ? "
        f"ORDER BY {TIME_COL}"
    )
    params = (int(cc_num), start.strftime(TIME_FORMAT), end.strftime(TIME_FORMAT))
    return pd.read_sql_query(query, conn, params=params)


def add_transaction(conn: sqlite3.Connection, tx: dict) -> None:
    """Insert one transaction (only the stored COLUMNS) into the database."""
    values = [_plain(tx[col]) for col in COLUMNS]
    values[COLUMNS.index(TIME_COL)] = pd.Timestamp(tx[TIME_COL]).strftime(TIME_FORMAT)
    placeholders = ", ".join("?" for _ in COLUMNS)
    conn.execute(
        f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) VALUES ({placeholders})",
        values,
    )


DECISIONS_TABLE = "decisions"


def ensure_decisions_table(conn: sqlite3.Connection) -> None:
    """Create the decisions table if it does not exist yet, and upgrade older tables."""
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {DECISIONS_TABLE} (
            trans_num TEXT PRIMARY KEY,
            cc_num INTEGER NOT NULL,
            {TIME_COL} TEXT NOT NULL,
            amt REAL NOT NULL,
            score REAL NOT NULL,
            zone TEXT NOT NULL CHECK (zone IN ('approve', 'investigate', 'block')),
            scored_at TEXT NOT NULL,
            rule TEXT
        )
        """
    )
    _add_rule_column(conn)
    conn.commit()


def _add_rule_column(conn: sqlite3.Connection) -> None:
    """Migration: tables created before the guardrail have no rule column.

    Existing rows get NULL, meaning no rule fired, which is true: the guardrail
    did not exist when they were scored. Safe to run any number of times.
    """
    columns = {row[1] for row in conn.execute(f"PRAGMA table_info({DECISIONS_TABLE})")}
    if "rule" not in columns:
        conn.execute(f"ALTER TABLE {DECISIONS_TABLE} ADD COLUMN rule TEXT")


def decision_exists(conn: sqlite3.Connection, trans_num: str) -> bool:
    """True if this transaction has already been scored and recorded."""
    row = conn.execute(
        f"SELECT 1 FROM {DECISIONS_TABLE} WHERE trans_num = ?", (trans_num,)
    ).fetchone()
    return row is not None


def record_decision(
    conn: sqlite3.Connection, tx: dict, score: float, zone: str, rule: str | None = None
) -> None:
    """Insert one decision, with the guardrail rule that changed its zone, if any.

    The caller commits.
    """
    conn.execute(
        f"INSERT INTO {DECISIONS_TABLE} "
        f"(trans_num, cc_num, {TIME_COL}, amt, score, zone, scored_at, rule) "
        f"VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            tx["trans_num"],
            int(tx["cc_num"]),
            pd.Timestamp(tx[TIME_COL]).strftime(TIME_FORMAT),
            float(tx["amt"]),
            score,
            zone,
            pd.Timestamp.now().strftime(TIME_FORMAT),
            rule,
        ),
    )


REPORTS_TABLE = "reports"


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    """Whether a table exists, so read-only callers can skip one that was never created."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def ensure_reports_table(conn: sqlite3.Connection) -> None:
    """Create the reports table if it does not exist yet."""
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {REPORTS_TABLE} (
            trans_num TEXT PRIMARY KEY REFERENCES {DECISIONS_TABLE} (trans_num),
            report_json TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def save_report(conn: sqlite3.Connection, trans_num: str, report_json: str, model: str) -> None:
    """Insert one report. The caller commits."""
    conn.execute(
        f"INSERT INTO {REPORTS_TABLE} (trans_num, report_json, model, created_at) "
        f"VALUES (?, ?, ?, ?)",
        (trans_num, report_json, model, pd.Timestamp.now().strftime(TIME_FORMAT)),
    )


def load_report(conn: sqlite3.Connection, trans_num: str) -> str | None:
    """Return the stored report JSON for a transaction, or None if there is none."""
    row = conn.execute(
        f"SELECT report_json FROM {REPORTS_TABLE} WHERE trans_num = ?", (trans_num,)
    ).fetchone()
    return row[0] if row else None


def pending_investigations(conn: sqlite3.Connection) -> list[str]:
    """Investigate decisions that have no stored report yet, oldest first."""
    rows = conn.execute(
        f"SELECT d.trans_num FROM {DECISIONS_TABLE} d "
        f"LEFT JOIN {REPORTS_TABLE} r ON d.trans_num = r.trans_num "
        f"WHERE d.zone = 'investigate' AND r.trans_num IS NULL "
        f"ORDER BY d.{TIME_COL}"
    ).fetchall()
    return [row[0] for row in rows]
