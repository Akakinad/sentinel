
"""The agent's tools: plain functions that return compact, safe summaries."""

import sqlite3
from pathlib import Path

from sentinel.rag.index import retrieve_policies
from sentinel.storage.history import fetch_customer_history

RECENT_ROWS = 10  # most recent purchases shown to the agent
MERCHANT_MAX_CHARS = 40  # merchant names are untrusted outside text
POLICY_RESULTS = 5  # k chosen in step 9d


def open_read_only(db_path: Path) -> sqlite3.Connection:
    """Open the history database so that nothing can be written."""
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)


def clean_merchant(name: str) -> str:
    """Strip the generator's 'fraud_' prefix and cap the length."""
    return str(name).removeprefix("fraud_")[:MERCHANT_MAX_CHARS]


def customer_history_summary(
    conn: sqlite3.Connection, cc_num: int, before: str, days: int = 30
) -> dict:
    """Summarise a customer's purchases in the `days` before `before`.

    Fraud labels are never included: in reality they arrive weeks later.
    """
    history = fetch_customer_history(conn, cc_num, before, days=days)
    if history.empty:
        return {"transactions": 0, "note": f"No purchases in the {days} days before {before}."}

    recent = history.tail(RECENT_ROWS)
    return {
        "transactions": int(len(history)),
        "average_amount": round(float(history["amt"].mean()), 2),
        "max_amount": round(float(history["amt"].max()), 2),
        "top_categories": {
            cat: int(n) for cat, n in history["category"].value_counts().head(3).items()
        },
        "recent": [
            {
                "time": row.trans_date_trans_time,
                "amount": round(float(row.amt), 2),
                "category": row.category,
                "merchant": clean_merchant(row.merchant),
            }
            for row in recent.itertuples()
        ],
    }


def policy_search(description: str, index_dir: Path, k: int = POLICY_RESULTS) -> list[dict]:
    """Return the k policies closest in meaning to the description."""
    return [
        {"policy_id": p["policy_id"], "title": p["title"], "text": p["text"]}
        for p in retrieve_policies(description, index_dir, k=k)
    ]
