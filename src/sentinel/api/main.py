"""Sentinel's web service: health check, scoring and decisions."""

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request

from sentinel.agent.investigator import ainvestigate
from sentinel.agent.tools import open_read_only
from sentinel.api.schemas import ScoreResponse, Transaction
from sentinel.data_sources import HISTORY_DB_PATH, MODEL_DIR, POLICY_INDEX_DIR
from sentinel.model.artifacts import load_model
from sentinel.scoring import score_transaction

logger = logging.getLogger("sentinel.api")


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


def json_safe(values: dict) -> dict:
    """Turn NaN into None (JSON null) and numpy numbers into plain Python numbers."""
    return {
        key: None if pd.isna(value) else (value.item() if hasattr(value, "item") else value)
        for key, value in values.items()
    }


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


@app.post("/score", response_model=ScoreResponse)
async def score(transaction: Transaction, request: Request) -> ScoreResponse:
    """Score one transaction; investigate it with the agent if it lands in the middle band."""
    tx = transaction.model_dump()
    report, error = None, None

    conn = open_read_only(HISTORY_DB_PATH)
    try:
        result = score_transaction(
            conn, tx, request.app.state.booster, request.app.state.metadata
        )
        if result["zone"] == "investigate":
            try:
                report = await ainvestigate(
                    conn, tx, result["score"], result["features"], POLICY_INDEX_DIR
                )
            except Exception as exc:  # the score must still reach the caller
                logger.exception("Investigation failed for %s", tx["trans_num"])
                error = f"investigation failed: {type(exc).__name__}"
    finally:
        conn.close()

    return ScoreResponse(
        trans_num=result["trans_num"],
        score=result["score"],
        zone=result["zone"],
        features=json_safe(result["features"]),
        report=report,
        investigation_error=error,
    )
