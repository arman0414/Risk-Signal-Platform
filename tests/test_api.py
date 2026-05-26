"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.db.models import Transaction
from src.db.session import get_db


@pytest.fixture
def client(wired_db):
    """Create test client with overridden DB dependency."""
    session = wired_db

    def override_get_db():
        yield session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, raise_server_exceptions=True) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def seeded_api_transaction(wired_db):
    """Seed a flagged transaction for API tests."""
    session = wired_db
    txn = Transaction(
        raw_features={"Amount": 200.0, "Time": 7200.0},
        engineered_features={"velocity_1h": 5.0, "device_fingerprint_hash": "test123"},
        predicted_risk_score=0.9,
        predicted_label=1,
    )
    session.add(txn)
    session.commit()
    return txn


def test_health(client):
    """Health endpoint should return healthy status."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_flagged_transactions(client, seeded_api_transaction):
    """Flagged transactions endpoint should return paginated results."""
    resp = client.get("/transactions/flagged")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] >= 1
    assert len(data["items"]) >= 1


def test_get_transaction(client, seeded_api_transaction):
    """Single transaction endpoint should return full details."""
    resp = client.get(f"/transactions/{seeded_api_transaction.id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == seeded_api_transaction.id


def test_get_transaction_not_found(client):
    """Missing transaction should return 404."""
    resp = client.get("/transactions/nonexistent")
    assert resp.status_code == 404


def test_score_without_model(client, monkeypatch):
    """Score endpoint should return 503 if model not loaded."""
    monkeypatch.setattr(
        "src.api.routes.get_predictor",
        lambda: (_ for _ in ()).throw(Exception("no model")),
    )
    payload = {"features": {"Amount": 100.0}}
    resp = client.post("/score", json=payload)
    assert resp.status_code == 503


def test_investigate(client, seeded_api_transaction):
    """Investigation endpoint should return structured result."""
    resp = client.post(f"/investigate/{seeded_api_transaction.id}?use_llm=false")
    assert resp.status_code == 200
    data = resp.json()
    assert "summary" in data
    assert data["recommended_action"] in ("approve", "decline", "review", "escalate")
