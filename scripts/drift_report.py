"""Drift report: each month of the replay period compared with the training data.

Reference is the training period (2019). For every month from July 2020 it shows
the PSI of each model feature and of the model score (no labels needed), then the
fraud rate and the model's performance on that month (labels needed: in
production these arrive weeks later, once fraud is confirmed).

Usage:
    uv run python scripts/drift_report.py
"""

from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from sentinel.data_sources import MODEL_DIR, PROJECT_ROOT, load_raw
from sentinel.features.pipeline import FEATURE_COLUMNS, build_features
from sentinel.model.artifacts import load_model
from sentinel.model.split import split_by_time
from sentinel.model.train import TARGET_COL
from sentinel.monitoring.drift import category_psi, psi

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
TIME_COL = "trans_date_trans_time"
REPLAY_START = "2020-07-01"


def feature_psi(reference: pd.Series, current: pd.Series) -> float:
    """PSI for one feature, choosing the categorical or numeric version."""
    if isinstance(reference.dtype, pd.CategoricalDtype):
        return category_psi(reference, current)
    return psi(reference, current)


def share(part, whole) -> float:
    """A percentage, or NaN when there is nothing to divide by."""
    return 100 * part / whole if whole else float("nan")


def main() -> None:
    booster, metadata = load_model(MODEL_DIR)
    low, high = metadata["low_threshold"], metadata["high_threshold"]

    print("Loading data and building features ...")
    features = build_features(load_raw())
    reference = split_by_time(features)["train"]
    times = pd.to_datetime(features[TIME_COL])
    replay = features[times >= REPLAY_START]

    print("Scoring and comparing ...")
    reference_scores = booster.predict(reference[FEATURE_COLUMNS])
    months = pd.to_datetime(replay[TIME_COL]).dt.to_period("M")

    report = {}
    for month, current in replay.groupby(months):
        scores = booster.predict(current[FEATURE_COLUMNS])
        fraud = current[TARGET_COL].to_numpy() == 1
        column = {name: feature_psi(reference[name], current[name]) for name in FEATURE_COLUMNS}
        column["model_score"] = psi(reference_scores, scores)
        column["fraud_rate_%"] = share(fraud.sum(), len(current))
        column["pr_auc"] = average_precision_score(fraud, scores)
        column["recall_at_investigate_%"] = share((scores[fraud] >= low).sum(), fraud.sum())
        column["precision_at_block_%"] = share(fraud[scores >= high].sum(), (scores >= high).sum())
        column["investigate_share_%"] = share(
            ((scores >= low) & (scores < high)).sum(), len(current)
        )
        column["transactions"] = len(current)
        report[str(month)] = column
    table = pd.DataFrame(report)

    print(f"\nReference: training period, fraud rate {100 * reference[TARGET_COL].mean():.2f}%")
    print(f"Thresholds: investigate from {low:.3f}, block from {high:.3f}")
    print("PSI: below 0.1 stable, 0.1-0.25 moderate, above 0.25 significant\n")
    with np.errstate(invalid="ignore"):
        print(table.round(3).to_string())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M}_drift.csv"
    table.to_csv(out)
    print(f"\nSaved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
