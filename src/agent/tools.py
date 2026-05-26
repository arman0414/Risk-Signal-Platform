"""LangChain tools for fraud investigation agent."""

import json
from typing import Any

import pandas as pd
from langchain_core.tools import tool
from sqlalchemy.orm import Session

from src.config import get_settings
from src.db.models import Transaction, TransactionHistory
from src.stats.analysis import summary_statistics


def _get_population_df() -> pd.DataFrame | None:
    """Load processed features DataFrame if available."""
    path = get_settings().data_processed_path
    if path.exists():
        return pd.read_parquet(path)
    return None


@tool
def get_transaction_details(transaction_id: str) -> str:
    """Retrieve full transaction record by ID including raw and engineered features.

    Args:
        transaction_id: UUID of the transaction to look up.

    Returns:
        JSON string with transaction details.
    """
    from src.db.session import get_session_factory

    session = get_session_factory()()
    try:
        txn = session.query(Transaction).filter_by(id=transaction_id).first()
        if not txn:
            return json.dumps({"error": f"Transaction {transaction_id} not found"})
        result = {
            "id": txn.id,
            "raw_features": txn.raw_features,
            "engineered_features": txn.engineered_features,
            "predicted_risk_score": txn.predicted_risk_score,
            "predicted_label": txn.predicted_label,
            "model_version": txn.model_version,
            "created_at": txn.created_at.isoformat() if txn.created_at else None,
        }
        return json.dumps(result, indent=2)
    finally:
        session.close()


@tool
def get_transaction_history(fingerprint_hash: str) -> str:
    """Retrieve prior transaction history for a device fingerprint hash.

    Args:
        fingerprint_hash: 12-char device fingerprint hash from engineered features.

    Returns:
        JSON string with aggregated history stats.
    """
    from src.db.session import get_session_factory

    session = get_session_factory()()
    try:
        history = (
            session.query(TransactionHistory).filter_by(fingerprint_hash=fingerprint_hash).first()
        )
        if not history:
            return json.dumps(
                {
                    "fingerprint_hash": fingerprint_hash,
                    "transaction_count": 0,
                    "total_amount": 0.0,
                    "message": "No prior history for this fingerprint",
                }
            )
        return json.dumps(
            {
                "fingerprint_hash": history.fingerprint_hash,
                "transaction_count": history.transaction_count,
                "total_amount": history.total_amount,
                "last_seen_at": history.last_seen_at.isoformat() if history.last_seen_at else None,
            },
            indent=2,
        )
    finally:
        session.close()


@tool
def get_risk_signal_breakdown(transaction_id: str) -> str:
    """Return engineered risk signals and their values for a transaction.

    Args:
        transaction_id: UUID of the transaction.

    Returns:
        JSON string with risk signal values and trigger flags.
    """
    from src.db.session import get_session_factory

    session = get_session_factory()()
    try:
        txn = session.query(Transaction).filter_by(id=transaction_id).first()
        if not txn:
            return json.dumps({"error": f"Transaction {transaction_id} not found"})

        eng = txn.engineered_features
        signals = {
            "velocity_1h": {
                "value": eng.get("velocity_1h"),
                "triggered": eng.get("velocity_1h", 0) > 10,
                "description": "High transaction velocity in 1-hour window",
            },
            "amount_zscore": {
                "value": eng.get("amount_zscore"),
                "triggered": abs(eng.get("amount_zscore", 0)) > 2,
                "description": "Amount deviates significantly from segment mean",
            },
            "unusual_hour_flag": {
                "value": eng.get("unusual_hour_flag"),
                "triggered": eng.get("unusual_hour_flag") == 1,
                "description": "Transaction occurred outside typical hours (6am-10pm)",
            },
            "amount_pca_ratio": {
                "value": eng.get("amount_pca_ratio"),
                "triggered": eng.get("amount_pca_ratio", 0) > 5,
                "description": "Unusual ratio between amount and PCA feature shape",
            },
            "device_fingerprint_hash": eng.get("device_fingerprint_hash"),
            "predicted_risk_score": txn.predicted_risk_score,
        }
        return json.dumps(signals, indent=2)
    finally:
        session.close()


@tool
def get_population_stats(feature_name: str) -> str:
    """Return summary statistics for a feature across the full dataset.

    Args:
        feature_name: Name of the feature column (e.g., Amount, velocity_1h).

    Returns:
        JSON string with population-level statistics per class.
    """
    df = _get_population_df()
    if df is None:
        return json.dumps({"error": "Processed dataset not available. Run make train first."})
    if feature_name not in df.columns:
        return json.dumps({"error": f"Feature '{feature_name}' not found in dataset"})

    stats = summary_statistics(df, numeric_cols=[feature_name])
    return json.dumps(stats, indent=2)


def get_all_tools() -> list:
    """Return list of all investigation tools."""
    return [
        get_transaction_details,
        get_transaction_history,
        get_risk_signal_breakdown,
        get_population_stats,
    ]


def query_transaction_details(session: Session, transaction_id: str) -> dict[str, Any]:
    """Direct DB query for transaction details (non-tool, for API use)."""
    txn = session.query(Transaction).filter_by(id=transaction_id).first()
    if not txn:
        return {"error": f"Transaction {transaction_id} not found"}
    return {
        "id": txn.id,
        "raw_features": txn.raw_features,
        "engineered_features": txn.engineered_features,
        "predicted_risk_score": txn.predicted_risk_score,
        "predicted_label": txn.predicted_label,
        "model_version": txn.model_version,
    }
