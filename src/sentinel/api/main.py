"""Sentinel's web service: health check, scoring and decisions."""

import logging
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request

from sentinel.agent.investigator import ainvestigate
from sentinel.agent.schema import RiskReport
from sentinel.agent.tools import open_read_only
from sentinel.api.auth import require_api_key
from sentinel.api.schemas import Decision, ScoreResponse, Transaction
from sentinel.data_sources import HISTORY_DB_PATH, MODEL_DIR, POLICY_INDEX_DIR
from sentinel.model.artifacts import load_model
from sentinel.scoring import score_transaction
from sentinel.storage.history import DECISIONS_TABLE, REPORTS_TABLE, load_report, table_exists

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


@app.post("/score", response_model=ScoreResponse, dependencies=[Depends(require_api_key)])
async def score(transaction: Transaction, request: Request) -> ScoreResponse:
    """Score one transaction; investigate it with the agent if it lands in the middle band."""
    tx = transaction.model_dump()
    report, error = None, None

    conn = open_read_only(HISTORY_DB_PATH)
    try:
        result = score_transaction(conn, tx, request.app.state.booster, request.app.state.metadata)
        if result["zone"] == "investigate":
            try:
                report = await ainvestigate(
                    conn,
                    tx,
                    result["score"],
                    result["features"],
                    POLICY_INDEX_DIR,
                    rule=result["rule"],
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
        rule=result["rule"],
        features=json_safe(result["features"]),
        explanation=result["explanation"],
        report=report,
        investigation_error=error,
    )


@app.get("/decisions", response_model=list[Decision], dependencies=[Depends(require_api_key)])
def decisions(
    limit: int = Query(50, ge=1, le=500),
    zone: Literal["approve", "investigate", "block"] | None = None,
) -> list[Decision]:
    """The most recent decisions, newest first, optionally filtered by zone.

    Each decision says whether it has a stored investigation report.
    """
    conn = open_read_only(HISTORY_DB_PATH)
    try:
        if table_exists(conn, REPORTS_TABLE):
            query = (
                f"SELECT d.*, r.trans_num IS NOT NULL AS investigated FROM {DECISIONS_TABLE} d "
                f"LEFT JOIN {REPORTS_TABLE} r ON r.trans_num = d.trans_num"
            )
        else:
            query = f"SELECT d.*, 0 AS investigated FROM {DECISIONS_TABLE} d"
        params: list = []
        if zone is not None:
            query += " WHERE d.zone = ?"
            params.append(zone)
        query += " ORDER BY d.trans_date_trans_time DESC LIMIT ?"
        params.append(limit)
        rows = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()
    return [
        Decision(**row) for row in rows.astype(object).where(rows.notna(), None).to_dict("records")
    ]


@app.get("/stats", dependencies=[Depends(require_api_key)])
def stats() -> dict:
    """Decision counts per zone, counted in the database, and the share sent to the LLM."""
    conn = open_read_only(HISTORY_DB_PATH)
    try:
        rows = conn.execute(
            f"SELECT zone, COUNT(*) FROM {DECISIONS_TABLE} GROUP BY zone"
        ).fetchall()
    finally:
        conn.close()
    counts = {"approve": 0, "investigate": 0, "block": 0, **dict(rows)}
    total = sum(counts.values())
    return {
        "total": total,
        "counts": counts,
        "llm_share": counts["investigate"] / total if total else 0.0,
    }


@app.get("/reports/{trans_num}", response_model=RiskReport, dependencies=[Depends(require_api_key)])
def get_report(trans_num: str) -> RiskReport:
    """The stored investigation report for one transaction."""
    conn = open_read_only(HISTORY_DB_PATH)
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (REPORTS_TABLE,)
        ).fetchone()
        raw = load_report(conn, trans_num) if has_table else None
    finally:
        conn.close()
    if raw is None:
        raise HTTPException(status_code=404, detail=f"No report for transaction {trans_num}")
    return RiskReport.model_validate_json(raw)
