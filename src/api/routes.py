"""FastAPI route handlers."""

from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from src.agent.investigator import investigate_transaction
from src.api.schemas import (
    HealthResponse,
    InvestigationResponse,
    PaginatedTransactions,
    ScoreRequest,
    ScoreResponse,
    StatsSummaryResponse,
    TransactionDetail,
    TransactionSummary,
)
from src.config import get_settings
from src.data.features import engineer_risk_signals
from src.db.models import Transaction
from src.db.session import get_db
from src.ml.predict import RiskPredictor
from src.stats.analysis import chi_square_categorical, compare_distributions, t_test_amount

router = APIRouter()

_predictor: RiskPredictor | None = None


def get_predictor() -> RiskPredictor:
    """Lazy-load risk predictor."""
    global _predictor
    if _predictor is None:
        _predictor = RiskPredictor()
    return _predictor


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="healthy")


@router.post("/score", response_model=ScoreResponse)
def score_transaction(request: ScoreRequest) -> ScoreResponse:
    """Score a transaction and return fraud risk probability."""
    try:
        predictor = get_predictor()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {e}") from e

    raw = request.features.model_dump()
    df = engineer_risk_signals(pd.DataFrame([raw]))
    row = df.iloc[0].to_dict()

    score = predictor.predict_proba(row)
    label = 1 if score >= get_settings().fraud_threshold else 0

    return ScoreResponse(
        risk_score=score,
        predicted_label=label,
    )


@router.post("/investigate/{transaction_id}", response_model=InvestigationResponse)
def investigate(transaction_id: str, use_llm: bool = True) -> InvestigationResponse:
    """Trigger fraud investigation agent for a flagged transaction."""
    result = investigate_transaction(transaction_id, use_llm=use_llm)
    return InvestigationResponse(**result.model_dump())


@router.get("/transactions/flagged", response_model=PaginatedTransactions)
def list_flagged_transactions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> PaginatedTransactions:
    """Return paginated list of flagged (fraud-predicted) transactions."""
    query = db.query(Transaction).filter(Transaction.predicted_label == 1)
    total = query.count()
    items = (
        query.order_by(Transaction.predicted_risk_score.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return PaginatedTransactions(
        items=[
            TransactionSummary(
                id=t.id,
                predicted_risk_score=t.predicted_risk_score,
                predicted_label=t.predicted_label,
                model_version=t.model_version,
                created_at=t.created_at,
            )
            for t in items
        ],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/transactions/{transaction_id}", response_model=TransactionDetail)
def get_transaction(
    transaction_id: str,
    db: Session = Depends(get_db),
) -> TransactionDetail:
    """Return single transaction with full risk breakdown."""
    txn = db.query(Transaction).filter_by(id=transaction_id).first()
    if not txn:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return TransactionDetail(
        id=txn.id,
        raw_features=txn.raw_features,
        engineered_features=txn.engineered_features,
        predicted_risk_score=txn.predicted_risk_score,
        predicted_label=txn.predicted_label,
        model_version=txn.model_version,
        created_at=txn.created_at,
    )


@router.get("/stats/summary", response_model=StatsSummaryResponse)
def stats_summary() -> StatsSummaryResponse:
    """Return population-level summary statistics and test results."""
    settings = get_settings()
    path = settings.data_processed_path

    if not path.exists():
        return StatsSummaryResponse(
            statistics={"message": "Run make train to generate processed data and statistics"}
        )

    df = pd.read_parquet(path)
    legit = df[df["Class"] == 0]["Amount"]
    fraud = df[df["Class"] == 1]["Amount"]

    stats: dict[str, Any] = {
        "total_transactions": len(df),
        "fraud_count": int(df["Class"].sum()),
        "fraud_rate": float(df["Class"].mean()),
        "amount_ks_test": compare_distributions(legit, fraud),
        "amount_t_test": t_test_amount(df),
    }

    if "time_of_day_bucket" in df.columns:
        stats["time_of_day_chi_square"] = chi_square_categorical(df, "time_of_day_bucket", "Class")

    if "velocity_1h" in df.columns:
        stats["velocity_ks_test"] = compare_distributions(
            df[df["Class"] == 0]["velocity_1h"],
            df[df["Class"] == 1]["velocity_1h"],
        )

    return StatsSummaryResponse(statistics=stats)
