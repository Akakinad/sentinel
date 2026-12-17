"""Train the fraud model end to end, save it to models/ and record the run in MLflow.

Usage:
    uv run python scripts/train_model.py
"""

from sklearn.metrics import average_precision_score

from sentinel.data_sources import MODEL_DIR, load_raw
from sentinel.features.pipeline import CATEGORIES, FEATURE_COLUMNS, build_features
from sentinel.model.artifacts import save_model
from sentinel.model.guardrails import large_amount_threshold
from sentinel.model.split import SPLITS, split_by_time
from sentinel.model.thresholds import choose_thresholds
from sentinel.model.tracking import log_results, training_run
from sentinel.model.train import BASE_PARAMS, RANDOM_SEED, TARGET_COL, train_model


def main() -> None:
    """Run every step from raw data to a saved model, inside one MLflow run."""
    with training_run() as run:
        print("1/6 Loading raw data ...")
        df = load_raw()

        print("2/6 Building features and splitting by time ...")
        parts = split_by_time(build_features(df))
        train, validate, test = parts["train"], parts["validate"], parts["test"]

        print("3/6 Training LightGBM ...")
        booster = train_model(train, validate).booster_

        print("4/6 Choosing thresholds and evaluating ...")
        val_scores = booster.predict(validate[FEATURE_COLUMNS])
        test_scores = booster.predict(test[FEATURE_COLUMNS])
        low, high = choose_thresholds(validate[TARGET_COL], val_scores)
        # The guardrail comes from the training split only, like everything the model learns.
        large_amount = large_amount_threshold(train.loc[train[TARGET_COL] == 1, "amt"])

        metadata = {
            "low_threshold": low,
            "high_threshold": high,
            "large_amount": large_amount,
            "feature_columns": FEATURE_COLUMNS,
            "categories": CATEGORIES,
            "best_iteration": int(booster.best_iteration),
            "trained_on": " to ".join(SPLITS["train"]),
            "validation_pr_auc": round(
                float(average_precision_score(validate[TARGET_COL], val_scores)), 4
            ),
            "test_pr_auc": round(float(average_precision_score(test[TARGET_COL], test_scores)), 4),
        }

        print("5/6 Saving model ...")
        save_model(booster, metadata, MODEL_DIR)

        print("6/6 Recording the results in MLflow ...")
        params = {**BASE_PARAMS, "random_seed": RANDOM_SEED, "large_amount": large_amount}
        log_results(params, metadata, MODEL_DIR, booster)

    print(f"Done. Saved to {MODEL_DIR}, MLflow run {run.info.run_id}")
    for key in (
        "best_iteration",
        "low_threshold",
        "high_threshold",
        "large_amount",
        "validation_pr_auc",
        "test_pr_auc",
    ):
        print(f"  {key}: {metadata[key]}")


if __name__ == "__main__":
    main()
