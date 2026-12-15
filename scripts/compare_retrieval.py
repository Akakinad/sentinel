"""Replay the agent's recorded policy searches through vector and hybrid search.

A policy counts as retrieved in a run if any of that run's searches returned it. Expected
policies come from the human labels. No LLM is called.

Usage:
    uv run python scripts/compare_retrieval.py evals/results/A.json evals/results/B.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

from sentinel.agent.tools import POLICY_RESULTS
from sentinel.data_sources import POLICY_INDEX_DIR, POLICY_MANUAL_PATH
from sentinel.rag.hybrid import hybrid_retrieve
from sentinel.rag.index import retrieve_policies
from sentinel.rag.policies import load_policies

METHODS = ["vector", "hybrid"]


def main(paths: list[str]) -> None:
    policies = load_policies(POLICY_MANUAL_PATH)
    cache: dict[tuple[str, str], list[str]] = {}

    def search(method: str, query: str) -> list[str]:
        if (method, query) not in cache:
            if method == "vector":
                hits = retrieve_policies(query, POLICY_INDEX_DIR, k=POLICY_RESULTS)
            else:
                hits = hybrid_retrieve(query, POLICY_INDEX_DIR, policies, k=POLICY_RESULTS)
            cache[(method, query)] = [h["policy_id"] for h in hits]
        return cache[(method, query)]

    expected_n = Counter()
    found = {m: Counter() for m in METHODS}
    ranked_first = {m: Counter() for m in METHODS}
    searches = mismatches = 0
    for path in paths:
        for case in json.loads(Path(path).read_text())["cases"]:
            for run in case["runs"]:
                if "error" in run:
                    continue
                for s in run["searches"]:
                    searches += 1
                    mismatches += search("vector", s["query"]) != s["results"]
                for method in METHODS:
                    results = [search(method, s["query"]) for s in run["searches"]]
                    returned = {pid for r in results for pid in r}
                    firsts = {r[0] for r in results if r}
                    for policy in case["expected"]:
                        found[method][policy] += policy in returned
                        ranked_first[method][policy] += policy in firsts
                for policy in case["expected"]:
                    expected_n[policy] += 1

    print(f"{searches} recorded searches; vector replay differs from the record in {mismatches}\n")
    print(
        f"{'policy':8}  {'expected':>8}  {'vector':>6}  {'hybrid':>6}  {'1st vec':>7}  {'1st hyb':>7}"
    )
    for policy in sorted(expected_n):
        print(
            f"{policy:8}  {expected_n[policy]:>8}  {found['vector'][policy]:>6}"
            f"  {found['hybrid'][policy]:>6}  {ranked_first['vector'][policy]:>7}"
            f"  {ranked_first['hybrid'][policy]:>7}"
        )
    total = sum(expected_n.values())
    for method in METHODS:
        print(
            f"\n{method}: {sum(found[method].values())}/{total} expected policies retrieved", end=""
        )
    print()


if __name__ == "__main__":
    main(sys.argv[1:])
