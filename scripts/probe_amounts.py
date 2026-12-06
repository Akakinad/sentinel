"""Score transactions at increasing amounts, changing nothing else.

Shows how the model behaves outside the range of amounts it saw as fraud
(in Sparkov no fraud exceeds 1,376 USD), and when the large-amount guardrail fires.

Usage:
    uv run python scripts/probe_amounts.py
"""

import sqlite3

from sentinel.data_sources import HISTORY_DB_PATH, MODEL_DIR
from sentinel.model.artifacts import load_model
from sentinel.scoring import score_transaction

AMOUNTS = [100, 300, 600, 1000, 1500, 2500, 5000, 10000]

# The dashboard's two scenarios: real customers with history.
SCENARIOS = {
    "night misc_net": {
        "trans_num": "probe",
        "cc_num": 374930071163758,
        "trans_date_trans_time": "2020-07-01 01:43:17",
        "category": "misc_net",
        "merchant": "probe",
        "city_pop": 31515,
        "lat": 42.2203,
        "long": -83.3583,
        "merch_lat": 41.572272,
        "merch_long": -83.620336,
    },
    "evening shopping_net": {
        "trans_num": "probe",
        "cc_num": 2703186189652095,
        "trans_date_trans_time": "2020-07-02 23:14:00",
        "category": "shopping_net",
        "merchant": "probe",
        "city_pop": 3495,
        "lat": 36.0788,
        "long": -81.1781,
        "merch_lat": 36.5,
        "merch_long": -81.6,
    },
}


def main() -> None:
    booster, metadata = load_model(MODEL_DIR)
    conn = sqlite3.connect(f"file:{HISTORY_DB_PATH}?mode=ro", uri=True)
    for name, base in SCENARIOS.items():
        print(f"\n{name}")
        print(f"{'amount':>8}  {'ratio':>6}  {'score':>7}  {'zone':12} rule")
        for amount in AMOUNTS:
            result = score_transaction(conn, {**base, "amt": amount}, booster, metadata)
            ratio = result["features"]["amt_ratio_30d"]
            print(
                f"{amount:>8,}  {ratio:>5.1f}x  {result['score']:>7.4f}  "
                f"{result['zone']:12} {result['rule'] or '-'}"
            )
    conn.close()


if __name__ == "__main__":
    main()
