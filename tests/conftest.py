"""Pytest configuration and shared fixtures."""

import os

# Required before Settings is loaded anywhere in tests
os.environ.setdefault("HF_API_TOKEN", "hf_test_token_for_pytest")

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.data.features import engineer_risk_signals
from src.db import session as db_session_module
from src.db.models import Base, InvestigationCase, Transaction, TransactionHistory
from src.db.session import reset_engine


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Generate synthetic credit card-like data for testing."""
    rng = np.random.default_rng(42)
    n = 500
    data: dict = {
        "Time": rng.uniform(0, 172800, n),
        "Amount": rng.exponential(50, n),
        "Class": rng.choice([0, 1], n, p=[0.95, 0.05]),
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0, 1, n)
    df = pd.DataFrame(data)
    return engineer_risk_signals(df)


@pytest.fixture
def db_session():
    """Create in-memory SQLite session for testing (shared connection)."""
    reset_engine()
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = Session()
    yield session
    session.close()
    reset_engine()


@pytest.fixture
def wired_db(db_session, monkeypatch):
    """Wire global DB session factory to the test in-memory engine."""
    engine = db_session.bind
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    monkeypatch.setattr(db_session_module, "_engine", engine)
    monkeypatch.setattr(db_session_module, "_SessionLocal", session_factory)
    return db_session


@pytest.fixture
def seeded_transaction(wired_db):
    """Create a sample transaction in the test database."""
    session = wired_db
    txn = Transaction(
        raw_features={"Amount": 150.0, "Time": 3600.0, "Class": 1.0},
        engineered_features={
            "velocity_1h": 15.0,
            "amount_zscore": 2.5,
            "time_of_day_bucket": 3,
            "unusual_hour_flag": 1,
            "amount_pca_ratio": 6.0,
            "device_fingerprint_hash": "abc123def456",
        },
        predicted_risk_score=0.85,
        predicted_label=1,
    )
    session.add(txn)
    session.flush()

    case = InvestigationCase(transaction_id=txn.id)
    session.add(case)

    history = TransactionHistory(
        fingerprint_hash="abc123def456",
        transaction_count=10,
        total_amount=1500.0,
    )
    session.add(history)
    session.commit()
    return txn
