"""Evaluate the investigator agent against a labelled case file.

Runs the agent several times on every labelled case and compares its cited
condition policies (POL-003 to POL-009) and its action with the human labels.
Policy recall is reported twice: for the final report, and for the LLM alone
(before code adds met policies it forgot). Results are saved to evals/results/
so runs can be compared over time.

Usage:
    uv run python scripts/run_evals.py                                   # gold set, 3 runs per case
    uv run python scripts/run_evals.py --cases evals/holdout_cases.csv   # held-out set
    uv run python scripts/run_evals.py --runs 1 --limit 2                # quick check
"""

import argparse
import csv
import json
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from sentinel.agent.investigator import MODEL_NAME, investigate
from sentinel.agent.tools import open_read_only
from sentinel.agent.version import AGENT_VERSION
from sentinel.data_sources import HISTORY_DB_PATH, MODEL_DIR, POLICY_INDEX_DIR, PROJECT_ROOT
from sentinel.model.artifacts import load_model
from sentinel.scoring import score_transaction
from sentinel.storage.history import COLUMNS, TABLE

GOLD_PATH = PROJECT_ROOT / "evals" / "gold_cases.csv"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
CONDITION_POLICIES = {f"POL-00{n}" for n in range(3, 10)}  # POL-003 ... POL-009
CASE_COLUMNS = [c for c in COLUMNS if c != "is_fraud"]  # never show the agent the label


def ratio(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0.0


def load_cases(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return [
            {
                "trans_num": row["trans_num"],
                "expected": sorted(filter(None, row["expected_policies"].split(";"))),
                "expected_action": row["expected_action"],
            }
            for row in csv.DictReader(f)
        ]


def load_transaction(conn, trans_num: str) -> dict:
    cur = conn.execute(
        f"SELECT {', '.join(CASE_COLUMNS)} FROM {TABLE} WHERE trans_num = ?", (trans_num,)
    )
    return dict(zip(CASE_COLUMNS, cur.fetchone(), strict=True))


def run_case(conn, booster, metadata, case: dict, runs: int) -> list[dict]:
    """Run the agent `runs` times on one case, the same way the API would."""
    tx = load_transaction(conn, case["trans_num"])
    scored = score_transaction(conn, tx, booster, metadata)
    results = []
    for i in range(runs):
        start = time.perf_counter()
        try:
            report = investigate(
                conn, tx, scored["score"], scored["features"], POLICY_INDEX_DIR, rule=scored["rule"]
            )
        except Exception as exc:  # a failed run is recorded, not fatal
            results.append({"run": i, "error": f"{type(exc).__name__}: {exc}"})
            continue
        cited = {p.policy_id for p in report.cited_policies} & CONDITION_POLICIES
        llm_cited = (cited - set(report.system_added_policies)) | (
            set(report.system_removed_policies) & CONDITION_POLICIES
        )
        results.append(
            {
                "run": i,
                "seconds": round(time.perf_counter() - start, 1),
                "cited": sorted(cited),
                "llm_cited": sorted(llm_cited),
                "action": report.recommended_action,
                "confidence": report.confidence,
                "searches": [s.model_dump() for s in report.searches],
            }
        )
    return results


def summarise(cases: list[dict]) -> dict:
    hits = misses = extras = correct = ok = errors = stable = 0
    llm_hits = llm_misses = llm_extras = 0
    policy_expected, policy_found, llm_found, actions = Counter(), Counter(), Counter(), Counter()
    for case in cases:
        expected = set(case["expected"])
        good_runs = [r for r in case["runs"] if "error" not in r]
        errors += len(case["runs"]) - len(good_runs)
        for r in good_runs:
            cited = set(r["cited"])
            llm_cited = set(r["llm_cited"])
            hits += len(cited & expected)
            misses += len(expected - cited)
            extras += len(cited - expected)
            llm_hits += len(llm_cited & expected)
            llm_misses += len(expected - llm_cited)
            llm_extras += len(llm_cited - expected)
            ok += 1
            correct += r["action"] == case["expected_action"]
            actions[f"{case['expected_action']} -> {r['action']}"] += 1
            for p in expected:
                policy_expected[p] += 1
                policy_found[p] += p in cited
                llm_found[p] += p in llm_cited
        answers = {(tuple(r["cited"]), r["action"]) for r in good_runs}
        stable += len(answers) == 1
    return {
        "runs_ok": ok,
        "runs_failed": errors,
        "policy_recall": ratio(hits, hits + misses),
        "llm_policy_recall": ratio(llm_hits, llm_hits + llm_misses),
        "policy_precision": ratio(hits, hits + extras),
        "llm_policy_precision": ratio(llm_hits, llm_hits + llm_extras),
        "action_accuracy": ratio(correct, ok),
        "stable_cases": f"{stable}/{len(cases)}",
        "per_policy_recall": {
            p: f"{policy_found[p]}/{policy_expected[p]}" for p in sorted(policy_expected)
        },
        "llm_per_policy_recall": {
            p: f"{llm_found[p]}/{policy_expected[p]}" for p in sorted(policy_expected)
        },
        "actions_expected_vs_given": dict(sorted(actions.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the agent against labelled cases.")
    parser.add_argument("--cases", type=Path, default=GOLD_PATH, help="the labelled case file")
    parser.add_argument("--runs", type=int, default=3, help="agent runs per case")
    parser.add_argument("--limit", type=int, default=None, help="only the first N cases")
    parser.add_argument(
        "--trace", action="store_true", help="record every agent run as an MLflow trace"
    )
    args = parser.parse_args()
    if args.trace:
        from sentinel.model.tracking import enable_agent_tracing

        enable_agent_tracing()

    cases_path = args.cases.resolve()
    cases = load_cases(cases_path)[: args.limit]
    booster, metadata = load_model(MODEL_DIR)
    conn = open_read_only(HISTORY_DB_PATH)
    print(
        f"Evaluating {MODEL_NAME} (agent {AGENT_VERSION}) on {cases_path.name}: "
        f"{len(cases)} cases x {args.runs} runs"
    )

    try:
        for n, case in enumerate(cases, start=1):
            case["runs"] = run_case(conn, booster, metadata, case, args.runs)
            given = ", ".join(r.get("action", "ERROR") for r in case["runs"])
            print(
                f"  {n:2}/{len(cases)}  {case['trans_num'][:8]}  expected {case['expected_action']:7}  got {given}"
            )
    finally:
        conn.close()

    summary = summarise(cases)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    result = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL_NAME,
        "agent_version": AGENT_VERSION,
        "git_commit": commit,
        "cases_file": str(cases_path.relative_to(PROJECT_ROOT)),
        "runs_per_case": args.runs,
        "summary": summary,
        "cases": cases,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M}_{MODEL_NAME}_{cases_path.stem}.json"
    out.write_text(json.dumps(result, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"Saved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
