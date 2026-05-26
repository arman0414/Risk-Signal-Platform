"""Fraud investigation agent using deterministic tool calls and HF Inference API."""

import json
import re
from typing import Any, Literal

from loguru import logger
from pydantic import BaseModel, Field

from src.agent.llm import generate
from src.agent.prompts import INVESTIGATION_PROMPT
from src.agent.tools import (
    get_population_stats,
    get_risk_signal_breakdown,
    get_transaction_details,
    get_transaction_history,
)
from src.db.models import InvestigationCase, InvestigationStatus
from src.db.session import get_session_factory


class InvestigationResult(BaseModel):
    """Structured output from fraud investigation."""

    transaction_id: str
    summary: str = Field(description="2-3 sentence investigation summary")
    risk_factors: list[str] = Field(description="Key risk factor bullet points")
    recommended_action: Literal["approve", "decline", "review", "escalate"]
    confidence: Literal["low", "medium", "high"]
    reasoning: str = Field(description="Detailed reasoning paragraph")


def _gather_investigation_data(transaction_id: str) -> dict[str, Any]:
    """Gather investigation data via deterministic tool calls."""
    txn_json = get_transaction_details.invoke({"transaction_id": transaction_id})
    txn = json.loads(txn_json)

    if "error" in txn:
        return {"error": txn["error"], "transaction_id": transaction_id}

    fingerprint = txn.get("engineered_features", {}).get("device_fingerprint_hash", "")
    history_json = get_transaction_history.invoke({"fingerprint_hash": fingerprint})
    signals_json = get_risk_signal_breakdown.invoke({"transaction_id": transaction_id})
    pop_stats_json = get_population_stats.invoke({"feature_name": "Amount"})

    return {
        "transaction_id": transaction_id,
        "transaction": txn,
        "history": json.loads(history_json),
        "signals": json.loads(signals_json),
        "population_stats": json.loads(pop_stats_json),
    }


def _extract_triggered_signals(signals: dict[str, Any]) -> list[str]:
    """Return names of triggered risk signals."""
    triggered: list[str] = []
    for name, info in signals.items():
        if isinstance(info, dict) and info.get("triggered"):
            triggered.append(name)
    return triggered


def build_investigation_context(data: dict[str, Any]) -> str:
    """Build structured context string for the LLM prompt."""
    return json.dumps(
        {
            "transaction": data.get("transaction"),
            "device_history": data.get("history"),
            "risk_signals": data.get("signals"),
            "population_stats": data.get("population_stats"),
        },
        indent=2,
        default=str,
    )


def _rule_based_action(
    signals: dict[str, Any], risk_score: float
) -> Literal["approve", "decline", "review", "escalate"]:
    """Derive recommended action from triggered signals and risk score."""
    triggered = _extract_triggered_signals(signals)
    if risk_score > 0.8 or len(triggered) >= 3:
        return "decline"
    if risk_score > 0.5 or len(triggered) >= 2:
        return "review"
    if risk_score > 0.3:
        return "review"
    return "approve"


def parse_investigation_output(
    raw_output: str,
    transaction_id: str,
    signals: dict[str, Any],
    risk_score: float = 0.5,
) -> InvestigationResult:
    """Parse LLM output into structured investigation result with robust fallback.

    Args:
        raw_output: Raw text from the LLM.
        transaction_id: Transaction under investigation.
        signals: Risk signal breakdown dict.
        risk_score: Model-predicted risk score for rule-based fallback.

    Returns:
        Parsed InvestigationResult.
    """
    triggered = _extract_triggered_signals(signals)
    text = raw_output.strip()

    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Attempt JSON parse
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return InvestigationResult(
                transaction_id=transaction_id,
                summary=data.get("summary", "Investigation completed."),
                risk_factors=data.get("risk_factors", triggered or ["Elevated risk score"]),
                recommended_action=_normalize_action(data.get("recommended_action", "review")),
                confidence=_normalize_confidence(data.get("confidence", "medium")),
                reasoning=data.get("reasoning", raw_output[:500]),
            )
        except (json.JSONDecodeError, ValueError):
            pass

    # Regex field extraction fallback
    parsed = _regex_extract_fields(text)
    if parsed.get("summary"):
        return InvestigationResult(
            transaction_id=transaction_id,
            summary=parsed["summary"],
            risk_factors=parsed.get("risk_factors")
            or triggered
            or ["Unable to parse risk factors"],
            recommended_action=_normalize_action(parsed.get("recommended_action", "review")),
            confidence=_normalize_confidence(parsed.get("confidence", "low")),
            reasoning=parsed.get("reasoning", raw_output[:500]),
        )

    # Deterministic rule-based fallback
    action = _rule_based_action(signals, risk_score)
    return InvestigationResult(
        transaction_id=transaction_id,
        summary="Investigation summary unavailable; using rule-based fallback.",
        risk_factors=triggered or [f"Risk score: {risk_score:.2f}"],
        recommended_action=action,
        confidence="low",
        reasoning=(
            f"LLM output could not be parsed. Rule-based action derived from "
            f"{len(triggered)} triggered risk signals."
        ),
    )


def _regex_extract_fields(text: str) -> dict[str, Any]:
    """Extract investigation fields from free-form text via regex."""
    result: dict[str, Any] = {}

    summary_match = re.search(r'"summary"\s*:\s*"([^"]+)"', text)
    if summary_match:
        result["summary"] = summary_match.group(1)

    reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]+)"', text)
    if reasoning_match:
        result["reasoning"] = reasoning_match.group(1)

    action_match = re.search(
        r'"recommended_action"\s*:\s*"(approve|decline|review|escalate)"', text
    )
    if action_match:
        result["recommended_action"] = action_match.group(1)

    confidence_match = re.search(r'"confidence"\s*:\s*"(low|medium|high)"', text)
    if confidence_match:
        result["confidence"] = confidence_match.group(1)

    factors_match = re.search(r'"risk_factors"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    if factors_match:
        factors = re.findall(r'"([^"]+)"', factors_match.group(1))
        if factors:
            result["risk_factors"] = factors

    return result


def _normalize_action(action: str) -> Literal["approve", "decline", "review", "escalate"]:
    """Normalize action string to valid literal."""
    action = action.lower().strip()
    valid = {"approve", "decline", "review", "escalate"}
    return action if action in valid else "review"  # type: ignore[return-value]


def _normalize_confidence(conf: str) -> Literal["low", "medium", "high"]:
    """Normalize confidence string to valid literal."""
    conf = conf.lower().strip()
    valid = {"low", "medium", "high"}
    return conf if conf in valid else "medium"  # type: ignore[return-value]


def _deterministic_investigation(data: dict[str, Any]) -> InvestigationResult:
    """Run rule-based investigation without calling the LLM."""
    transaction_id = data["transaction_id"]
    if "error" in data:
        return InvestigationResult(
            transaction_id=transaction_id,
            summary=f"Transaction {transaction_id} could not be found.",
            risk_factors=["Transaction not found in database"],
            recommended_action="review",
            confidence="low",
            reasoning="Unable to locate transaction for investigation.",
        )

    txn = data["transaction"]
    signals = data["signals"]
    risk_score = txn.get("predicted_risk_score", 0.5)
    triggered = _extract_triggered_signals(signals)
    action = _rule_based_action(signals, risk_score)

    if risk_score > 0.8 or len(triggered) >= 3:
        confidence: Literal["low", "medium", "high"] = "high"
    elif risk_score > 0.5 or len(triggered) >= 2:
        confidence = "medium"
    else:
        confidence = "low"

    amount = txn.get("raw_features", {}).get("Amount", "unknown")
    return InvestigationResult(
        transaction_id=transaction_id,
        summary=(
            f"Transaction {transaction_id} flagged with risk score {risk_score:.2f}. "
            f"Amount: ${amount}. {len(triggered)} risk signals triggered."
        ),
        risk_factors=[f"{name}: triggered" for name in triggered]
        or [f"Risk score: {risk_score:.2f}"],
        recommended_action=action,
        confidence=confidence,
        reasoning=(
            f"Rule-based analysis shows predicted fraud probability of {risk_score:.2%}. "
            f"Triggered signals: {', '.join(triggered) or 'none'}. "
            f"Recommendation: {action}."
        ),
    )


def investigate_transaction(
    transaction_id: str,
    use_llm: bool = True,
) -> InvestigationResult:
    """Run fraud investigation for a flagged transaction.

    Gathers data via deterministic tool calls, then optionally calls the
    Hugging Face Inference API for LLM synthesis. Falls back to rule-based
    investigation if LLM is disabled or unavailable.

    Args:
        transaction_id: UUID of transaction to investigate.
        use_llm: If True, call HF Inference API; otherwise use rules only.

    Returns:
        Structured InvestigationResult.
    """
    logger.info("Investigating transaction {} (use_llm={})", transaction_id, use_llm)
    data = _gather_investigation_data(transaction_id)

    if "error" in data:
        result = _deterministic_investigation(data)
        _persist_investigation(transaction_id, result)
        return result

    if use_llm:
        try:
            context = build_investigation_context(data)
            prompt = INVESTIGATION_PROMPT.format(context=context)
            raw_output = generate(prompt)
            risk_score = data["transaction"].get("predicted_risk_score", 0.5)
            result = parse_investigation_output(
                raw_output, transaction_id, data["signals"], risk_score
            )
        except Exception as exc:
            logger.warning("LLM investigation failed ({}), falling back to rules", exc)
            result = _deterministic_investigation(data)
    else:
        result = _deterministic_investigation(data)

    _persist_investigation(transaction_id, result)
    return result


def _persist_investigation(transaction_id: str, result: InvestigationResult) -> None:
    """Save investigation result to database."""
    session = get_session_factory()()
    try:
        case = (
            session.query(InvestigationCase)
            .filter_by(transaction_id=transaction_id)
            .order_by(InvestigationCase.created_at.desc())
            .first()
        )
        if case:
            case.status = InvestigationStatus.resolved
            case.llm_summary = result.summary
            case.recommended_action = result.recommended_action
            session.commit()
    finally:
        session.close()
