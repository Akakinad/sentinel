
"""Sentinel's web service: health check, scoring and decisions."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from sentinel.data_sources import HISTORY_DB_PATH, MODEL_DIR, POLICY_INDEX_DIR
from sentinel.model.artifacts import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup, not on every request."""
    app.state.booster, app.state.metadata = load_model(MODEL_DIR)
    yield


app = FastAPI(
    title="Sentinel",
    description="Real-time fraud scoring with an AI investigator.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict:
    """Is the service up, which model is loaded, and are its data sources present?"""
    meta = request.app.state.metadata
    return {
        "status": "ok",
        "model_trees": meta["best_iteration"],
        "thresholds": {"investigate": meta["low_threshold"], "block": meta["high_threshold"]},
        "history_db_present": HISTORY_DB_PATH.exists(),
        "policy_index_present": POLICY_INDEX_DIR.exists(),
    }
