"""SQLAlchemy ORM models."""

import enum
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Enum, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class InvestigationStatus(enum.Enum):
    """Status of an investigation case."""

    open = "open"
    investigating = "investigating"
    resolved = "resolved"


class Transaction(Base):
    """Stored transaction with ML predictions and feature payloads."""

    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    raw_features: Mapped[dict] = mapped_column(JSON, nullable=False)
    engineered_features: Mapped[dict] = mapped_column(JSON, nullable=False)
    predicted_risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_label: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), default="random_forest_v1")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    investigation_cases: Mapped[list["InvestigationCase"]] = relationship(
        back_populates="transaction"
    )


class InvestigationCase(Base):
    """LLM investigation case linked to a flagged transaction."""

    __tablename__ = "investigation_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    transaction_id: Mapped[str] = mapped_column(String(36), ForeignKey("transactions.id"))
    status: Mapped[InvestigationStatus] = mapped_column(
        Enum(InvestigationStatus), default=InvestigationStatus.open
    )
    llm_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    recommended_action: Mapped[str | None] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    transaction: Mapped["Transaction"] = relationship(back_populates="investigation_cases")


class TransactionHistory(Base):
    """Aggregated history for device fingerprint lookups."""

    __tablename__ = "transaction_history"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    fingerprint_hash: Mapped[str] = mapped_column(String(12), index=True, nullable=False)
    transaction_count: Mapped[int] = mapped_column(Integer, default=0)
    total_amount: Mapped[float] = mapped_column(Float, default=0.0)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
