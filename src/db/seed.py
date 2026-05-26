"""Seed database with sample flagged transactions."""

import random
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from loguru import logger
from sqlalchemy.orm import Session

from src.config import get_settings
from src.data.features import engineer_risk_signals, get_engineered_feature_names
from src.data.loader import load_creditcard_data
from src.db.models import InvestigationCase, InvestigationStatus, Transaction, TransactionHistory
from src.ml.predict import RiskPredictor


def _row_to_dict(row: pd.Series, cols: list[str]) -> dict[str, Any]:
    """Convert DataFrame row to JSON-serializable dict."""
    return {
        col: float(row[col]) if isinstance(row[col], (float, int)) else row[col] for col in cols
    }


def seed_flagged_transactions(
    session: Session,
    n_samples: int = 50,
    data_path: str | None = None,
) -> list[str]:
    """Seed database with flagged transactions and related history.

    Args:
        session: SQLAlchemy session.
        n_samples: Number of flagged transactions to create.
        data_path: Path to creditcard.csv; uses settings default if None.

    Returns:
        List of created transaction IDs.
    """
    settings = get_settings()
    path = data_path or str(settings.data_raw_path)

    try:
        df = load_creditcard_data(path)
        df = engineer_risk_signals(df)
    except FileNotFoundError:
        logger.warning("Dataset not found; generating synthetic seed data")
        df = _generate_synthetic_data(n_samples * 3)

    predictor = None
    try:
        predictor = RiskPredictor()
    except Exception:
        logger.warning("Model not found; using heuristic risk scores for seeding")

    # Prefer fraud rows, supplement with high-risk legit if needed
    fraud_df = df[df["Class"] == 1]
    if len(fraud_df) >= n_samples:
        sample_df = fraud_df.sample(n=n_samples, random_state=settings.random_state)
    else:
        extra = df[df["Class"] == 0].sample(
            n=n_samples - len(fraud_df), random_state=settings.random_state
        )
        sample_df = pd.concat([fraud_df, extra])

    base_cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time", "Class"]
    eng_cols = get_engineered_feature_names()
    transaction_ids: list[str] = []

    for _, row in sample_df.iterrows():
        raw = _row_to_dict(row, base_cols)
        engineered = _row_to_dict(row, eng_cols)

        if predictor:
            score = predictor.predict_proba({**raw, **engineered})
            label = 1 if score >= settings.fraud_threshold else 0
        else:
            score = 0.7 + random.random() * 0.3
            label = 1

        txn = Transaction(
            raw_features=raw,
            engineered_features=engineered,
            predicted_risk_score=score,
            predicted_label=label,
        )
        session.add(txn)
        session.flush()

        case = InvestigationCase(
            transaction_id=txn.id,
            status=InvestigationStatus.open,
        )
        session.add(case)

        fp = engineered.get("device_fingerprint_hash", "unknown")
        history = session.query(TransactionHistory).filter_by(fingerprint_hash=fp).first()
        amount = float(raw.get("Amount", 0))
        if history:
            history.transaction_count += 1
            history.total_amount += amount
            history.last_seen_at = datetime.utcnow()
        else:
            history = TransactionHistory(
                fingerprint_hash=fp,
                transaction_count=random.randint(1, 20),
                total_amount=amount * random.randint(1, 10),
                last_seen_at=datetime.utcnow() - timedelta(days=random.randint(0, 30)),
            )
            session.add(history)

        transaction_ids.append(txn.id)

    session.commit()
    logger.info("Seeded {} flagged transactions", len(transaction_ids))
    return transaction_ids


def _generate_synthetic_data(n: int) -> pd.DataFrame:
    """Generate minimal synthetic data when Kaggle CSV is unavailable."""
    import numpy as np

    rng = np.random.default_rng(42)
    data: dict[str, Any] = {"Time": rng.uniform(0, 172800, n), "Amount": rng.exponential(50, n)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0, 1, n)
    data["Class"] = rng.choice([0, 1], n, p=[0.998, 0.002])
    df = pd.DataFrame(data)
    return engineer_risk_signals(df)
