"""API tests: the real FastAPI app with a fake model, a fake investigator and a temporary database.

The model and the LLM are covered by their own evaluations; these tests check that the
API handles whatever they return. Nothing here reads models/, data/ or calls OpenAI.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sentinel.agent.schema import RiskReport
from sentinel.api import main
from sentinel.storage.history import (
    REPORTS_TABLE,
    ensure_decisions_table,
    ensure_reports_table,
    record_decision,
    save_report,
    table_exists,
)

METADATA = {
    "low_threshold": 0.1,
    "high_threshold": 0.8,
    "large_amount": 1500.0,
    "best_iteration": 7,
}


API_KEY = "test-key"


class FixedScore:
    """A stand-in model that gives every transaction the same score."""

    def __init__(self, score: float):
        self.score = score

    def predict(self, rows, pred_contrib=False):
        if pred_contrib:  # no push from any feature, and a zero base value
            return np.zeros((1, rows.shape[1] + 1))
        return [self.score]


def fake_report(trans_num: str, score: float = 0.5) -> RiskReport:
    return RiskReport(
        recommended_action="HOLD",
        summary="Fake investigation for the API tests.",
        evidence=[{"source": "transaction", "finding": "Amount checked."}],
        cited_policies=[{"policy_id": "POL-002", "reason": "In the investigation band."}],
        confidence="medium",
        transaction_id=trans_num,
        risk_score=score,
        model="fake",
    )


def tx_json(make_tx, amt: float = 50.0) -> dict:
    """An incoming transaction as the API receives it (no fraud label)."""
    tx = make_tx("2020-07-03 12:00:00", amt, n=99)
    tx.pop("is_fraud")
    return tx


def seed_decisions(conn, make_tx, rows: list[tuple[str, str, str | None]]) -> None:
    """Store decisions as (time, zone, rule)."""
    ensure_decisions_table(conn)
    for n, (time, zone, rule) in enumerate(rows):
        record_decision(conn, make_tx(time, 100.0, n=n), 0.5, zone, rule)
    conn.commit()


@pytest.fixture
def api(monkeypatch, tmp_path, history_db, make_tx):
    """Start the real app against a temporary database, with a model score we choose."""
    conn = history_db([make_tx("2020-07-01 10:00:00", 40.0), make_tx("2020-07-02 10:00:00", 60.0)])
    calls: list[str] = []
    clients: list[TestClient] = []

    def start(score: float, investigation_fails: bool = False) -> TestClient:
        async def fake_ainvestigate(conn, tx, model_score, features, index_dir, rule=None):
            calls.append(tx["trans_num"])
            if investigation_fails:
                raise RuntimeError("LLM unavailable")
            return fake_report(tx["trans_num"], model_score)

        monkeypatch.setattr(main, "HISTORY_DB_PATH", tmp_path / "history.db")
        monkeypatch.setattr(main, "POLICY_INDEX_DIR", tmp_path)
        monkeypatch.setattr(main, "load_model", lambda model_dir: (FixedScore(score), METADATA))
        monkeypatch.setattr(main, "ainvestigate", fake_ainvestigate)
        monkeypatch.setenv("SENTINEL_API_KEY", API_KEY)
        client = TestClient(main.app, headers={"X-API-Key": API_KEY})
        client.__enter__()  # runs the startup (lifespan), like a real server
        clients.append(client)
        return client

    yield SimpleNamespace(start=start, calls=calls, conn=conn)
    for client in clients:
        client.__exit__(None, None, None)


# /health


def test_health_reports_the_loaded_model(api):
    body = api.start(0.01).get("/health").json()
    assert body["status"] == "ok"
    assert body["model_trees"] == 7
    assert body["thresholds"] == {"investigate": 0.1, "block": 0.8}


# /score


def test_low_score_is_approved_without_investigation(api, make_tx):
    body = api.start(0.01).post("/score", json=tx_json(make_tx)).json()
    assert (body["zone"], body["rule"], body["report"]) == ("approve", None, None)
    assert api.calls == []


def test_high_score_is_blocked_without_investigation(api, make_tx):
    body = api.start(0.95).post("/score", json=tx_json(make_tx)).json()
    assert body["zone"] == "block"
    assert api.calls == []


def test_middle_score_is_investigated(api, make_tx):
    tx = tx_json(make_tx)
    body = api.start(0.5).post("/score", json=tx).json()
    assert body["zone"] == "investigate"
    assert body["report"]["transaction_id"] == tx["trans_num"]
    assert body["investigation_error"] is None
    assert api.calls == [tx["trans_num"]]


def test_a_failed_investigation_still_returns_the_score(api, make_tx):
    response = api.start(0.5, investigation_fails=True).post("/score", json=tx_json(make_tx))
    assert response.status_code == 200
    body = response.json()
    assert body["score"] == 0.5
    assert body["report"] is None
    assert "RuntimeError" in body["investigation_error"]


def test_guardrail_raises_a_large_purchase_the_model_approves(api, make_tx):
    body = api.start(0.01).post("/score", json=tx_json(make_tx, amt=5000.0)).json()
    assert (body["zone"], body["rule"]) == ("investigate", "large_amount")


def test_an_invalid_transaction_is_rejected(api, make_tx):
    tx = tx_json(make_tx)
    del tx["amt"]
    assert api.start(0.01).post("/score", json=tx).status_code == 422


# /decisions


def test_decisions_are_newest_first_with_their_rule(api, make_tx):
    # Regression: a rule column mixing text and NULL reads as NaN and crashed /decisions.
    seed_decisions(
        api.conn,
        make_tx,
        [
            ("2020-07-02 09:00:00", "investigate", None),
            ("2020-07-03 09:00:00", "investigate", "large_amount"),
        ],
    )
    body = api.start(0.01).get("/decisions").json()
    assert [d["rule"] for d in body] == ["large_amount", None]


def test_decisions_without_any_rule_do_not_crash(api, make_tx):
    # An all-NULL rule column reads as None, not NaN; the mixed case is the real regression.
    seed_decisions(
        api.conn,
        make_tx,
        [("2020-07-02 09:00:00", "approve", None), ("2020-07-03 09:00:00", "block", None)],
    )
    response = api.start(0.01).get("/decisions")
    assert response.status_code == 200
    assert [d["rule"] for d in response.json()] == [None, None]


def test_decisions_can_be_filtered_by_zone(api, make_tx):
    seed_decisions(
        api.conn,
        make_tx,
        [("2020-07-02 09:00:00", "approve", None), ("2020-07-03 09:00:00", "block", None)],
    )
    body = api.start(0.01).get("/decisions", params={"zone": "approve"}).json()
    assert [d["zone"] for d in body] == ["approve"]


def test_decisions_say_which_cases_have_a_report(api, make_tx):
    seed_decisions(
        api.conn,
        make_tx,
        [
            ("2020-07-02 09:00:00", "investigate", None),
            ("2020-07-03 09:00:00", "investigate", None),
        ],
    )
    reported = make_tx("2020-07-02 09:00:00", 100.0, n=0)["trans_num"]
    ensure_reports_table(api.conn)
    save_report(api.conn, reported, fake_report(reported).model_dump_json(), "fake")
    api.conn.commit()
    body = api.start(0.01).get("/decisions").json()
    assert [d["investigated"] for d in body] == [False, True]
    assert body[1]["trans_num"] == reported


def test_decisions_work_before_any_report_exists(api, make_tx):
    # A fresh database has no reports table yet; the read-only API must not crash.
    seed_decisions(api.conn, make_tx, [("2020-07-02 09:00:00", "investigate", None)])
    assert not table_exists(api.conn, REPORTS_TABLE)
    body = api.start(0.01).get("/decisions").json()
    assert [d["investigated"] for d in body] == [False]


# /stats


def test_stats_count_decisions_per_zone(api, make_tx):
    seed_decisions(
        api.conn,
        make_tx,
        [
            ("2020-07-02 09:00:00", "approve", None),
            ("2020-07-02 10:00:00", "approve", None),
            ("2020-07-03 09:00:00", "investigate", None),
        ],
    )
    body = api.start(0.01).get("/stats").json()
    assert body["total"] == 3
    assert body["counts"] == {"approve": 2, "investigate": 1, "block": 0}


# /reports


def test_a_stored_report_is_returned(api):
    ensure_reports_table(api.conn)
    save_report(api.conn, "t-42", fake_report("t-42").model_dump_json(), "fake")
    api.conn.commit()
    body = api.start(0.01).get("/reports/t-42").json()
    assert body["transaction_id"] == "t-42"


def test_an_unknown_report_is_404(api):
    assert api.start(0.01).get("/reports/no-such-id").status_code == 404


# API key


def test_a_request_without_the_key_is_rejected_but_health_stays_open(api):
    client = api.start(0.01)
    del client.headers["X-API-Key"]
    assert client.get("/stats").status_code == 401
    assert client.get("/health").status_code == 200


def test_a_wrong_key_is_rejected(api):
    client = api.start(0.01)
    assert client.get("/stats", headers={"X-API-Key": "wrong"}).status_code == 401


def test_score_needs_the_key_too(api, make_tx):
    client = api.start(0.5)
    response = client.post("/score", json=tx_json(make_tx), headers={"X-API-Key": "wrong"})
    assert response.status_code == 401
    assert api.calls == []  # rejected before any investigation (no OpenAI cost)


def test_without_a_configured_key_the_api_fails_closed(api, monkeypatch):
    client = api.start(0.01)
    monkeypatch.delenv("SENTINEL_API_KEY")
    assert client.get("/stats").status_code == 503


# Explanation


def test_a_score_comes_with_its_explanation(api, make_tx):
    body = api.start(0.01).post("/score", json=tx_json(make_tx)).json()
    explanation = body["explanation"]
    assert len(explanation["top"]) == 5
    assert {"feature", "value", "shap"} <= explanation["top"][0].keys()
