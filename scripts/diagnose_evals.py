"""Show, case by case, where an eval run went wrong: missed and extra policies, wrong actions.

Usage:
    uv run python scripts/diagnose_evals.py evals/results/20261203-1321_gpt-6-luna.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose one eval result file.")
    parser.add_argument("result", type=Path, help="a file in evals/results/")
    args = parser.parse_args()

    data = json.loads(args.result.read_text())
    missed, extra = Counter(), Counter()

    for n, case in enumerate(data["cases"], start=1):
        expected = set(case["expected"])
        print(
            f"{n:2}. {case['trans_num'][:8]}  expected {case['expected_action']:7}  {', '.join(case['expected']) or '(none)'}"
        )
        for r in case["runs"]:
            if "error" in r:
                print(f"      run {r['run']}: ERROR {r['error']}")
                continue
            cited = set(r["cited"])
            m, e = sorted(expected - cited), sorted(cited - expected)
            missed.update(m)
            extra.update(e)
            mark = "ok" if r["action"] == case["expected_action"] else "XX"
            print(
                f"      run {r['run']}: {mark} {r['action']:7}  missed {', '.join(m) or '-':24}  extra {', '.join(e) or '-'}"
            )

    print(f"\nMissed (should cite, didn't): {dict(missed.most_common())}")
    print(f"Extra (cited, doesn't apply): {dict(extra.most_common())}")


if __name__ == "__main__":
    main()
