"""Tests for agent tools and investigation."""

import json
from unittest.mock import patch

from src.agent.investigator import investigate_transaction


def test_get_transaction_details(seeded_transaction):
    """Tool should return transaction JSON with expected keys."""
    from src.agent.tools import get_transaction_details

    result = json.loads(get_transaction_details.invoke({"transaction_id": seeded_transaction.id}))
    assert result["id"] == seeded_transaction.id
    assert "raw_features" in result
    assert "predicted_risk_score" in result


def test_get_transaction_history(seeded_transaction):
    """Tool should return fingerprint history."""
    from src.agent.tools import get_transaction_history

    fp = seeded_transaction.engineered_features["device_fingerprint_hash"]
    result = json.loads(get_transaction_history.invoke({"fingerprint_hash": fp}))
    assert result["transaction_count"] == 10
    assert result["total_amount"] == 1500.0


def test_get_risk_signal_breakdown(seeded_transaction):
    """Tool should return risk signals with trigger flags."""
    from src.agent.tools import get_risk_signal_breakdown

    result = json.loads(get_risk_signal_breakdown.invoke({"transaction_id": seeded_transaction.id}))
    assert result["velocity_1h"]["triggered"] is True
    assert result["amount_zscore"]["triggered"] is True


def test_get_transaction_details_not_found(wired_db):
    """Tool should return error for missing transaction."""
    from src.agent.tools import get_transaction_details

    result = json.loads(get_transaction_details.invoke({"transaction_id": "nonexistent-id"}))
    assert "error" in result


@patch("src.agent.investigator.generate")
def test_investigate_returns_valid_structure(mock_generate, seeded_transaction):
    """Investigation with mocked LLM should return valid structured output."""
    mock_generate.return_value = json.dumps(
        {
            "summary": "Test summary of suspicious transaction activity.",
            "risk_factors": ["high amount", "unusual hour"],
            "recommended_action": "review",
            "confidence": "medium",
            "reasoning": "Test reasoning based on triggered signals.",
        }
    )
    result = investigate_transaction(seeded_transaction.id, use_llm=True)
    assert result.summary == "Test summary of suspicious transaction activity."
    assert result.recommended_action in {"approve", "decline", "review", "escalate"}
    assert result.confidence in {"low", "medium", "high"}
    mock_generate.assert_called_once()


def test_investigate_rule_based_fallback(seeded_transaction):
    """Investigation without LLM should use rule-based fallback."""
    result = investigate_transaction(seeded_transaction.id, use_llm=False)
    assert result.transaction_id == seeded_transaction.id
    assert result.recommended_action in {"approve", "decline", "review", "escalate"}
    assert len(result.risk_factors) >= 1


@patch("src.agent.investigator.generate")
def test_investigate_parses_json_with_code_fence(mock_generate, seeded_transaction):
    """Parser should strip markdown fences from LLM output."""
    mock_generate.return_value = """```json
{
  "summary": "Fenced JSON summary.",
  "risk_factors": ["velocity spike"],
  "recommended_action": "decline",
  "confidence": "high",
  "reasoning": "Multiple signals triggered."
}
```"""
    result = investigate_transaction(seeded_transaction.id, use_llm=True)
    assert result.summary == "Fenced JSON summary."
    assert result.recommended_action == "decline"


@patch("src.agent.investigator.generate")
def test_investigate_llm_failure_falls_back(mock_generate, seeded_transaction):
    """LLM errors should fall back to rule-based investigation."""
    mock_generate.side_effect = RuntimeError("API unavailable")
    result = investigate_transaction(seeded_transaction.id, use_llm=True)
    assert result.transaction_id == seeded_transaction.id
    assert result.recommended_action in {"approve", "decline", "review", "escalate"}
