"""Prompts for fraud investigation agent."""

INVESTIGATION_PROMPT = """You are reviewing a flagged credit card transaction.

CONTEXT:
{context}

Produce a structured investigation report as a single JSON object with this exact schema:
{{
  "summary": "2-3 sentence summary of why this transaction looks suspicious",
  "risk_factors": ["factor 1", "factor 2"],
  "recommended_action": "approve" | "decline" | "review" | "escalate",
  "confidence": "low" | "medium" | "high",
  "reasoning": "1 paragraph explaining the recommendation"
}}

Return ONLY the JSON object. No markdown fences, no explanation outside the JSON.
"""
