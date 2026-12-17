"""Point an alias of the registered model at a version, and record why.

An alias is a decision, not a side effect of training: @champion is what production
should use, @challenger a compared candidate. The reason and time are kept as tags.

Usage:
    uv run python scripts/promote_model.py --version 1 --alias champion --reason "..."
"""

import argparse
from datetime import datetime

import mlflow
from mlflow.exceptions import MlflowException

from sentinel.model.tracking import REGISTERED_MODEL, TRACKING_URI


def main() -> None:
    parser = argparse.ArgumentParser(description="Point a model alias at a version.")
    parser.add_argument("--version", required=True, help="the model version to point at")
    parser.add_argument("--alias", required=True, help="e.g. champion or challenger")
    parser.add_argument("--reason", required=True, help="why this version gets the alias")
    args = parser.parse_args()

    client = mlflow.MlflowClient(TRACKING_URI)
    version = client.get_model_version(REGISTERED_MODEL, args.version)  # fails if missing
    try:
        previous = client.get_model_version_by_alias(REGISTERED_MODEL, args.alias).version
    except MlflowException:
        previous = None

    client.set_registered_model_alias(REGISTERED_MODEL, args.alias, version.version)
    client.set_model_version_tag(
        REGISTERED_MODEL, version.version, f"{args.alias}_reason", args.reason
    )
    client.set_model_version_tag(
        REGISTERED_MODEL,
        version.version,
        f"{args.alias}_since",
        datetime.now().isoformat(timespec="seconds"),
    )
    was = f" (was version {previous})" if previous else ""
    print(f"@{args.alias} -> {REGISTERED_MODEL} version {version.version}{was}")


if __name__ == "__main__":
    main()
