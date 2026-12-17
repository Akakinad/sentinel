"""Record training runs and agent traces with MLflow.

Runs and traces are stored locally in mlruns/ (git-ignored). Browse them with:
    uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5001
"""

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow

from sentinel.data_sources import PROJECT_ROOT

MLFLOW_DIR = PROJECT_ROOT / "mlruns"
TRACKING_URI = f"sqlite:///{MLFLOW_DIR / 'mlflow.db'}"
EXPERIMENT = "sentinel-fraud-model"
AGENT_EXPERIMENT = "sentinel-agent-traces"
REGISTERED_MODEL = "sentinel-fraud-model"  # Model Registry entry for every candidate
METRICS = ["validation_pr_auc", "test_pr_auc", "best_iteration", "low_threshold", "high_threshold"]


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, cwd=PROJECT_ROOT)
    return result.stdout.strip()


def git_commit() -> str:
    """The short hash of the code that trained the model."""
    return _git("rev-parse", "--short", "HEAD") or "unknown"


def git_dirty() -> bool:
    """True if tracked files had uncommitted changes: the commit alone does not describe the code."""
    return bool(_git("status", "--porcelain", "--untracked-files=no"))


def _use_experiment(name: str = EXPERIMENT) -> None:
    MLFLOW_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(MLFLOW_DIR / "artifacts" / name).as_uri())
    mlflow.set_experiment(name)


@contextmanager
def training_run() -> Iterator[mlflow.ActiveRun]:
    """Wrap a whole training in one MLflow run, so its duration is the real training time.

    If training fails inside the block, MLflow marks the run FAILED.
    """
    _use_experiment()
    with mlflow.start_run() as run:
        mlflow.set_tags({"git_commit": git_commit(), "git_dirty": str(git_dirty()).lower()})
        yield run


def log_results(params: dict, metadata: dict, model_dir: Path, booster=None) -> None:
    """Record the settings, metrics and model files of the active run.

    With a booster, also log it as an MLflow model and register a new version of it.
    """
    mlflow.log_params(params)
    mlflow.log_param("trained_on", metadata["trained_on"])
    mlflow.log_metrics({name: metadata[name] for name in METRICS})
    mlflow.log_artifacts(str(model_dir), artifact_path="model")
    if booster is not None:
        mlflow.lightgbm.log_model(booster, name="lightgbm", registered_model_name=REGISTERED_MODEL)


def enable_agent_tracing() -> None:
    """Record every agent run as an MLflow trace: LLM calls, tool calls, timing and tokens."""
    import mlflow.pydantic_ai  # loaded only when tracing is switched on

    _use_experiment(AGENT_EXPERIMENT)
    mlflow.pydantic_ai.autolog()


COMPARISON_EXPERIMENT = "sentinel-model-comparison"


@contextmanager
def comparison_run() -> Iterator[mlflow.ActiveRun]:
    """An MLflow run in the model-comparison experiment, tagged with the Git state."""
    _use_experiment(COMPARISON_EXPERIMENT)
    tags = {"git_commit": git_commit(), "git_dirty": str(git_dirty())}
    with mlflow.start_run(tags=tags) as run:
        yield run
