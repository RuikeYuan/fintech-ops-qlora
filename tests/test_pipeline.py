from __future__ import annotations

import json
from fastapi.testclient import TestClient

from src.build_dataset import build_datasets
from src.schema import TriageDecision, parse_and_validate_decision
from src.serve import app


def test_dataset_generation_and_schema_validity():
    train_path, eval_path = build_datasets(train_size=243, eval_size=54, seed=42)
    train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(train_rows) == 243
    assert len(eval_rows) == 54
    for row in train_rows[:20] + eval_rows[:20]:
        TriageDecision.model_validate(row["target"])


def test_strict_json_parser_and_validator():
    valid_raw = json.dumps(
        {
            "provider": "mollie",
            "incident_type": "webhook_timeout",
            "severity": "P2",
            "recommended_action": "retry_with_backoff",
            "requires_idempotency_key": True,
            "retry_allowed": True,
            "max_retries": 5,
            "escalation_team": "payments_backend",
            "summary": "Retry mollie webhook delivery with exponential backoff.",
        }
    )
    j_ok, s_ok, dec, err = parse_and_validate_decision(valid_raw)
    assert j_ok and s_ok and dec is not None and err == ""

    bad_extra = json.loads(valid_raw)
    bad_extra["hallucinated_field"] = 123
    j_ok2, s_ok2, dec2, _ = parse_and_validate_decision(json.dumps(bad_extra))
    assert j_ok2 and not s_ok2 and dec2 is None


def test_fastapi_triage_service():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/schema").status_code == 200
        resp = client.post(
            "/v1/triage",
            json={"incident_text": "ERROR mollie API returned HTTP 429 Too Many Requests during sync job_12345"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["decision"]["provider"] == "mollie"
        assert data["decision"]["incident_type"] == "rate_limit_429"
