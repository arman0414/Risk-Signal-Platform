"""Pydantic request/response models for API."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class TransactionFeatures(BaseModel):
    """Raw transaction features for scoring."""

    Time: float = 0.0
    Amount: float = Field(..., ge=0)
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0


class ScoreRequest(BaseModel):
    """Request body for /score endpoint."""

    features: TransactionFeatures


class ScoreResponse(BaseModel):
    """Risk scoring response."""

    risk_score: float = Field(..., ge=0, le=1)
    predicted_label: int
    model_version: str = "random_forest_v1"


class InvestigationResponse(BaseModel):
    """Structured investigation result."""

    transaction_id: str
    summary: str
    risk_factors: list[str]
    recommended_action: Literal["approve", "decline", "review", "escalate"]
    confidence: Literal["low", "medium", "high"]
    reasoning: str


class TransactionSummary(BaseModel):
    """Summary of a stored transaction."""

    id: str
    predicted_risk_score: float
    predicted_label: int
    model_version: str
    created_at: datetime | None = None


class TransactionDetail(BaseModel):
    """Full transaction detail with features."""

    id: str
    raw_features: dict[str, Any]
    engineered_features: dict[str, Any]
    predicted_risk_score: float
    predicted_label: int
    model_version: str
    created_at: datetime | None = None


class PaginatedTransactions(BaseModel):
    """Paginated list of flagged transactions."""

    items: list[TransactionSummary]
    total: int
    page: int
    page_size: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str = "0.1.0"


class StatsSummaryResponse(BaseModel):
    """Population statistics summary."""

    statistics: dict[str, Any]
