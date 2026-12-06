"""Online feature building, including the new-customer regression."""

import math

from conftest import OTHER_CARD

from sentinel.scoring import build_online_features


def test_new_customer_without_history_does_not_crash(history_db, make_tx):
    # Regression (14f): an empty history turned numeric columns into object
    # dtype, and np.radians crashed. The database has other customers, not ours.
    conn = history_db([make_tx("2020-07-01 10:00:00", 30.0, cc_num=OTHER_CARD)])

    row = build_online_features(conn, make_tx("2020-07-03 12:00:00", 50.0))

    assert len(row) == 1
    assert row["tx_count_1h"].iloc[0] == 0
    assert row["tx_count_24h"].iloc[0] == 0
    assert math.isnan(row["amt_ratio_30d"].iloc[0])  # no average to compare with
    assert row["distance_km"].iloc[0] > 0  # the calculation that used to crash


def test_features_only_use_earlier_transactions(history_db, make_tx):
    conn = history_db(
        [
            make_tx("2020-07-03 11:30:00", 20.0, n=1),  # 30 minutes before: counts
            make_tx("2020-07-03 12:30:00", 20.0, n=2),  # 30 minutes after: must not count
        ]
    )

    row = build_online_features(conn, make_tx("2020-07-03 12:00:00", 50.0, n=3))

    assert row["tx_count_1h"].iloc[0] == 1


def test_amount_ratio_uses_the_30_day_average(history_db, make_tx):
    conn = history_db(
        [
            make_tx("2020-06-20 10:00:00", 20.0, n=1),
            make_tx("2020-06-25 10:00:00", 20.0, n=2),
            make_tx("2020-07-01 10:00:00", 20.0, n=3),
        ]
    )

    row = build_online_features(conn, make_tx("2020-07-03 12:00:00", 100.0, n=4))

    assert row["amt_ratio_30d"].iloc[0] == 5.0
