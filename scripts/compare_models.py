"""Compare the LightGBM model with a neural network (MLP) on the same data.

Same features, same time splits, same metrics: PR-AUC on the test period, and recall when
both models send the same share of transactions to review (LightGBM's investigate share).
Results go to MLflow (experiment sentinel-model-comparison) and evals/results/.

Usage:
    uv run --group compare python scripts/compare_models.py
"""

import dataclasses
import json
import time
from datetime import datetime

import mlflow
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from sentinel.data_sources import MODEL_DIR, PROJECT_ROOT, load_raw
from sentinel.features.pipeline import FEATURE_COLUMNS, build_features
from sentinel.model.artifacts import load_model
from sentinel.model.neural import predict, train_mlp
from sentinel.model.split import split_by_time
from sentinel.model.tabular_prep import CATEGORY_COL, fit_prep
from sentinel.model.tracking import REGISTERED_MODEL, comparison_run
from sentinel.model.train import RANDOM_SEED, TARGET_COL

RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
PARTS = ("train", "validate", "test")
NUMERIC = [c for c in FEATURE_COLUMNS if c != CATEGORY_COL]
# A small, bounded tuning sweep; the winner is chosen on validation PR-AUC only.
MLP_SETUPS = {
    "A": {"learning_rate": 1e-3, "patience": 3, "model_options": {"hidden": (128, 64)}},
    "B": {"learning_rate": 1e-3, "patience": 5, "model_options": {"hidden": (256, 128, 64)}},
    "C": {"learning_rate": 3e-4, "patience": 5, "model_options": {"hidden": (128, 64)}},
    "D": {
        "learning_rate": 3e-4,
        "patience": 5,
        "model_options": {"hidden": (256, 128), "dropout": 0.2},
    },
}


def evaluate(labels: np.ndarray, scores: np.ndarray, budget: float, micros: float) -> dict:
    """Threshold-free metrics, plus recall and precision when the top `budget` share is reviewed."""
    k = max(1, round(budget * len(scores)))
    reviewed = np.argsort(-scores, kind="stable")[:k]
    caught = int(labels[reviewed].sum())
    return {
        "test_pr_auc": round(float(average_precision_score(labels, scores)), 4),
        "test_roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "recall_at_budget": round(caught / int(labels.sum()), 4),
        "precision_at_budget": round(caught / k, 4),
        "microseconds_per_transaction": round(micros, 2),
    }


def microseconds_per_row(score, rows: int) -> float:
    """Wall time of one scoring pass, per transaction."""
    start = time.perf_counter()
    score()
    return (time.perf_counter() - start) / rows * 1e6


def main() -> None:
    print("1/4 Loading data and building features ...")
    parts = split_by_time(build_features(load_raw()))
    labels = {p: parts[p][TARGET_COL].to_numpy(np.int64) for p in PARTS}
    test = parts["test"]

    print("2/4 LightGBM: scoring the test period with the saved model ...")
    booster, metadata = load_model(MODEL_DIR)
    lgb_scores = booster.predict(test[FEATURE_COLUMNS])
    lgb_us = microseconds_per_row(lambda: booster.predict(test[FEATURE_COLUMNS]), len(test))
    budget = float((lgb_scores >= metadata["low_threshold"]).mean())

    print("3/4 MLP: preprocessing fitted on train only, then trying each setup ...")
    prep = fit_prep(parts["train"], NUMERIC)
    inputs = {p: prep.transform(parts[p]) for p in PARTS}
    sweep = []
    for name, setup in MLP_SETUPS.items():
        start = time.perf_counter()
        trained, trained_history = train_mlp(
            (*inputs["train"], labels["train"]),
            (*inputs["validate"], labels["validate"]),
            len(prep.categories),
            seed=RANDOM_SEED,
            learning_rate=setup["learning_rate"],
            patience=setup["patience"],
            model_options=setup["model_options"],
        )
        seconds = time.perf_counter() - start
        best_val = max(h["val_pr_auc"] for h in trained_history)
        print(f"    setup {name}: validation PR-AUC {best_val:.4f}, {len(trained_history)} epochs")
        sweep.append(
            {
                "setup": name,
                "val_pr_auc": round(best_val, 4),
                "epochs": len(trained_history),
                "train_seconds": round(seconds, 1),
                "model": trained,
                "history": trained_history,
            }
        )
    chosen = max(sweep, key=lambda s: s["val_pr_auc"])  # chosen on validation only
    model, history, train_seconds = chosen["model"], chosen["history"], chosen["train_seconds"]
    mlp_scores = predict(model, *inputs["test"])
    mlp_us = microseconds_per_row(lambda: predict(model, *inputs["test"]), len(test))

    print("4/4 Comparing on the test period ...")
    results = {
        "lightgbm": evaluate(labels["test"], lgb_scores, budget, lgb_us),
        "mlp": evaluate(labels["test"], mlp_scores, budget, mlp_us),
    }
    best = max(history, key=lambda h: h["val_pr_auc"])
    mlp_training = {
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "best_val_pr_auc": round(best["val_pr_auc"], 4),
        "train_seconds": round(train_seconds, 1),
    }

    print(
        f"\nReview budget: top {budget:.3%} of test transactions (LightGBM's investigate share)\n"
    )
    print(f"{'metric':30} {'LightGBM':>10} {'MLP':>10}")
    for metric in results["lightgbm"]:
        print(f"{metric:30} {results['lightgbm'][metric]:>10} {results['mlp'][metric]:>10}")
    print(
        f"\nMLP setup {chosen['setup']}: {mlp_training['epochs_run']} epochs, best epoch {mlp_training['best_epoch']}, "
        f"validation PR-AUC {mlp_training['best_val_pr_auc']}, "
        f"trained in {mlp_training['train_seconds']} s on one CPU thread"
    )

    with comparison_run() as run:
        mlflow.log_params(
            {
                "review_budget": round(budget, 5),
                "mlp_setup": chosen["setup"],
                "mlp_setups": json.dumps(MLP_SETUPS),
                "mlp_batch_size": 4096,
                "mlp_threads": 1,
                "seed": RANDOM_SEED,
            }
        )
        for name, metrics in results.items():
            mlflow.log_metrics({f"{name}_{key}": value for key, value in metrics.items()})
        mlflow.log_metrics({f"mlp_{key}": value for key, value in mlp_training.items()})
        # The MLP needs its preprocessing (fitted on 2019) to be usable later.
        mlflow.log_dict(dataclasses.asdict(prep), "mlp_preprocessing.json")
        mlflow.pytorch.log_model(
            model,
            name="mlp",
            registered_model_name=REGISTERED_MODEL,
            serialization_format="pickle",  # pt2 cannot trace our two-input network
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M}_model_comparison.json"
    sweep_summary = [{k: v for k, v in s.items() if k not in ("model", "history")} for s in sweep]
    record = {
        "budget": budget,
        "results": results,
        "mlp_setup": chosen["setup"],
        "mlp_training": mlp_training,
        "sweep": sweep_summary,
    }
    out.write_text(json.dumps({**record, "history": history}, indent=2))
    print(f"MLflow run {run.info.run_id}; saved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
