from __future__ import annotations

import json
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


ProviderType = Literal[
    "stripe",
    "mollie",
    "paypal",
    "chargebee",
    "wise",
    "revolut",
    "ponto",
    "payt",
    "unknown",
]

IncidentType = Literal[
    "webhook_timeout",
    "duplicate_charge",
    "payment_failed_3ds",
    "sepa_settlement_delay",
    "rate_limit_429",
    "signature_mismatch",
    "subscription_sync_drift",
    "chargeback_dispute",
    "refund_failed",
]

SeverityType = Literal["P1", "P2", "P3"]

ActionType = Literal[
    "retry_with_backoff",
    "trigger_idempotent_refund",
    "resync_subscription_state",
    "rotate_webhook_secret",
    "escalate_to_payments_ops",
    "notify_customer_3ds",
    "open_dispute_evidence",
]

TeamType = Literal[
    "none",
    "payments_backend",
    "billing_ops",
    "fraud_risk",
    "customer_support",
]


class TriageDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: ProviderType
    incident_type: IncidentType
    severity: SeverityType
    recommended_action: ActionType
    requires_idempotency_key: bool
    retry_allowed: bool
    max_retries: int = Field(ge=0, le=5)
    escalation_team: TeamType
    summary: str = Field(min_length=10, max_length=240)


SYSTEM_PROMPT = (
    "You are a Fintech Payment-Operations Triage Engine. "
    "Analyze the raw payment webhook alert or support log and output ONLY a single minified valid JSON object "
    "matching the exact schema with keys: "
    "provider, incident_type, severity, recommended_action, requires_idempotency_key, "
    "retry_allowed, max_retries, escalation_team, summary. "
    "No markdown code fences, no explanations outside JSON."
)


def build_prompt_prefix(incident_text: str) -> str:
    return f"<s>[INST] {SYSTEM_PROMPT}\n\nIncident Log:\n{incident_text.strip()} [/INST]"


def build_training_sample(incident_text: str, decision: TriageDecision) -> tuple[str, str]:
    prefix = build_prompt_prefix(incident_text)
    completion = json.dumps(decision.model_dump(), ensure_ascii=False, separators=(",", ":")) + "</s>"
    return prefix, completion


def extract_json_object(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def parse_and_validate_decision(raw_text: str) -> tuple[bool, bool, TriageDecision | None, str]:
    """Returns (json_parsed, schema_valid, decision_or_none, error_msg)."""
    try:
        obj = extract_json_object(raw_text)
    except Exception as exc:
        return False, False, None, f"JSON parse error: {exc}"

    try:
        decision = TriageDecision.model_validate(obj)
        return True, True, decision, ""
    except Exception as exc:
        return True, False, None, f"Schema validation error: {exc}"
