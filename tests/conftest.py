"""Shared test fixtures: tiny synthetic transaction histories, never real data."""

import sqlite3

import pandas as pd
import pytest

from sentinel.storage.history import COLUMNS, create_history_db

CARD = 4000_0000_0000_0001  # the made-up customer under test
OTHER_CARD = 4000_0000_0000_0002  # a different made-up customer


@pytest.fixture
def make_tx():
    """Build one synthetic transaction; only time and amount usually matter."""

    def build(
        time: str, amt: float, category: str = "grocery_pos", cc_num: int = CARD, n: int = 0
    ) -> dict:
        return {
            "trans_num": f"t-{cc_num}-{time}-{n}",
            "cc_num": cc_num,
            "trans_date_trans_time": time,
            "amt": amt,
            "category": category,
            "merchant": "Test Shop",
            "city_pop": 1000,
            "lat": 40.0,
            "long": -75.0,
            "merch_lat": 40.1,
            "merch_long": -75.1,
            "is_fraud": 0,
        }

    return build


@pytest.fixture
def history_db(tmp_path):
    """Build a temporary history database with the real create_history_db."""
    connections = []

    def build(transactions: list[dict]) -> sqlite3.Connection:
        db_path = tmp_path / "history.db"
        frame = pd.DataFrame(transactions, columns=COLUMNS)
        create_history_db(frame, db_path, before="2100-01-01")
        conn = sqlite3.connect(db_path)
        connections.append(conn)
        return conn

    yield build
    for conn in connections:
        conn.close()
