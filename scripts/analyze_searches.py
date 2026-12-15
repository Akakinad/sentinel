"""Analyse the agent's real policy searches, as recorded in eval results files.

For every run: did the policies a human expects appear in what the agent's searches
returned? And when the LLM forgot to cite a policy, had search returned it?

Usage:
    uv run python scripts/analyze_searches.py evals/results/A.json evals/results/B.json
"""

import json
import sys
from collections import Counter
from pathlib import Path


def main(paths: list[str]) -> None:
    runs = queries = no_search = 0
    expected_n, retrieved, first, missed, missed_retrieved = (Counter() for _ in range(5))
    for path in paths:
        for case in json.loads(Path(path).read_text())["cases"]:
            for run in case["runs"]:
                if "error" in run:
                    continue
                runs += 1
                queries += len(run["searches"])
                no_search += not run["searches"]
                returned = {pid for s in run["searches"] for pid in s["results"]}
                ranked_first = {s["results"][0] for s in run["searches"] if s["results"]}
                for policy in case["expected"]:
                    expected_n[policy] += 1
                    retrieved[policy] += policy in returned
                    first[policy] += policy in ranked_first
                    if policy not in run["llm_cited"]:
                        missed[policy] += 1
                        missed_retrieved[policy] += policy in returned

    print(f"{runs} runs, {queries} searches ({queries / runs:.1f} per run), ")
    print(f"{no_search} runs without any search\n")
    header = f"{'policy':8}  {'expected':>8}  {'retrieved':>9}  {'ranked 1st':>10}"
    print(f"{header}  {'LLM missed':>10}  {'missed though retrieved':>23}")
    for policy in sorted(expected_n):
        print(
            f"{policy:8}  {expected_n[policy]:>8}  {retrieved[policy]:>9}  {first[policy]:>10}"
            f"  {missed[policy]:>10}  {missed_retrieved[policy]:>23}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
