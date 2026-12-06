"""Evaluate policy retrieval on harder queries: paraphrased and multi-policy.

Step 9's queries reused the policies' own words, so its scores were optimistic.
These describe each situation in different words, the way an agent might.
Tests policy_search, exactly the function the agent calls.

Usage:
    uv run python scripts/eval_retrieval.py
"""

import json
from datetime import datetime

from sentinel.agent.tools import policy_search
from sentinel.data_sources import POLICY_INDEX_DIR, PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

# Paraphrased: one policy each, described without its own key words.
SINGLE = [
    ("the model is extremely sure this payment is fraudulent, decline it right away", "POL-001"),
    ("the model can't decide, so a person should look at it", "POL-002"),
    ("this shopper is spending far more than they normally do", "POL-003"),
    ("a pricey internet order with nothing comparable in the past month", "POL-004"),
    ("the same card swiped many times within a few minutes", "POL-005"),
    ("a tiny charge of a couple of dollars, then an expensive purchase", "POL-006"),
    ("an internet order placed in the middle of the night", "POL-007"),
    ("the merchant type has a lot of fraud", "POL-008"),
    ("a brand-new card we know nothing about", "POL-009"),
    ("can the customer's age or job be used as a signal", "POL-010"),
    ("how quickly must we phone the customer after freezing a payment", "POL-011"),
    ("what must a recommendation document so it can be reviewed later", "POL-012"),
]

# Multi-policy: one description that touches several policies at once.
MULTI = [
    (
        "a 1,500 dollar internet order at 2am, twenty times the usual amount",
        {"POL-003", "POL-004", "POL-007"},
    ),
    ("a 2 dollar charge, then a 700 dollar web order late at night", {"POL-006", "POL-007"}),
    (
        "four purchases within ten minutes on a card with no earlier activity",
        {"POL-005", "POL-009"},
    ),
    (
        "an expensive misc_net order at 1am, far above the customer's normal spending",
        {"POL-003", "POL-007", "POL-008"},
    ),
]


def top5(query: str) -> list[str]:
    return [p["policy_id"] for p in policy_search(query, POLICY_INDEX_DIR, k=5)]


def main() -> None:
    rows = []
    hits = {1: 0, 3: 0, 5: 0}

    print("Paraphrased, one policy each:")
    for query, expected in SINGLE:
        ids = top5(query)
        rank = ids.index(expected) + 1 if expected in ids else None
        for k in hits:
            hits[k] += rank is not None and rank <= k
        print(f"  {f'rank {rank}' if rank else 'MISS':7} {expected}  {query}")
        rows.append({"query": query, "expected": [expected], "top5": ids})

    print("\nMulti-policy (recall in the top 5):")
    found = total = 0
    for query, expected in MULTI:
        ids = top5(query)
        got = expected & set(ids)
        found += len(got)
        total += len(expected)
        missing = ", ".join(sorted(expected - got)) or "-"
        print(f"  {len(got)}/{len(expected)}  missing {missing:18} {query}")
        rows.append({"query": query, "expected": sorted(expected), "top5": ids})

    n = len(SINGLE)
    summary = {
        "hit@1": round(hits[1] / n, 3),
        "hit@3": round(hits[3] / n, 3),
        "hit@5": round(hits[5] / n, 3),
        "multi_recall@5": round(found / total, 3),
    }
    print(json.dumps(summary, indent=2))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M}_retrieval.json"
    out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2))
    print(f"Saved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
