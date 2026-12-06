"""The written policy definitions (14b), tested at their boundaries."""

import pytest

from sentinel.agent.policy_checks import check_policies

NOW = "2020-07-03 12:00:00"


def met(conn, tx) -> set[str]:
    """The IDs of the policies whose conditions are met."""
    return {c.policy_id for c in check_policies(conn, tx) if c.met}


@pytest.mark.parametrize(("amount", "expected"), [(100.0, True), (99.0, False)])
def test_pol003_five_times_the_average_is_the_boundary(history_db, make_tx, amount, expected):
    conn = history_db([make_tx("2020-06-25 10:00:00", 20.0, n=i) for i in range(3)])
    assert ("POL-003" in met(conn, make_tx(NOW, amount, n=9))) is expected


@pytest.mark.parametrize(("earlier", "expected"), [(999.99, True), (1000.0, False)])
def test_pol004_similar_means_at_least_80_percent(history_db, make_tx, earlier, expected):
    # 80% of 1,250 is 1,000: an earlier purchase of 1,000 is "similar".
    conn = history_db([make_tx("2020-06-25 10:00:00", earlier, category="shopping_net", n=1)])
    tx = make_tx(NOW, 1250.0, category="shopping_net", n=2)
    assert ("POL-004" in met(conn, tx)) is expected


@pytest.mark.parametrize(("earlier_count", "expected"), [(2, True), (1, False)])
def test_pol005_three_in_an_hour_includes_this_one(history_db, make_tx, earlier_count, expected):
    conn = history_db(
        [make_tx(f"2020-07-03 11:{30 + 10 * i}:00", 10.0, n=i) for i in range(earlier_count)]
    )
    assert ("POL-005" in met(conn, make_tx(NOW, 10.0, n=9))) is expected


@pytest.mark.parametrize(
    ("small", "amount", "expected"),
    [
        (4.99, 200.01, True),
        (5.00, 200.01, False),  # 5 USD is not "under 5"
        (4.99, 200.00, False),  # 200 USD is not "above 200"
    ],
)
def test_pol006_test_charge_then_large_purchase(history_db, make_tx, small, amount, expected):
    conn = history_db([make_tx("2020-07-03 08:00:00", small, n=1)])
    assert ("POL-006" in met(conn, make_tx(NOW, amount, n=2))) is expected


@pytest.mark.parametrize(
    ("time", "category", "expected"),
    [
        ("2020-07-03 22:00:00", "shopping_net", True),
        ("2020-07-04 03:59:59", "shopping_net", True),
        ("2020-07-04 04:00:00", "shopping_net", False),
        ("2020-07-03 21:59:59", "shopping_net", False),
        ("2020-07-03 23:00:00", "grocery_pos", False),  # in a shop, not online
    ],
)
def test_pol007_night_window_and_online(history_db, make_tx, time, category, expected):
    conn = history_db([make_tx("2020-06-25 10:00:00", 20.0, n=1)])
    assert ("POL-007" in met(conn, make_tx(time, 250.0, category=category, n=2))) is expected


def test_pol009_no_history_and_pol008_from_the_category(history_db, make_tx):
    conn = history_db([])
    assert met(conn, make_tx(NOW, 50.0, category="misc_net")) == {"POL-008", "POL-009"}
