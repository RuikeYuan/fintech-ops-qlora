from __future__ import annotations

import json
import random
from pathlib import Path

from src.schema import TriageDecision

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

PROVIDERS = ["stripe", "mollie", "paypal", "chargebee", "wise", "revolut", "ponto", "payt"]
MERCHANTS_TRAIN = [
    "NordicCloud BV", "DeltaPay NL", "HagueSaaS", "TulipCommerce", "EuroFleet",
    "RotterdamLogistics", "UtrechtHealth", "BeneluxRetail", "KanaalTech", "VondelSoft",
]
MERCHANTS_EVAL = [
    "AmstelPay BV", "EindhovenRobotics", "LeidenBioLab", "SchipholCargo", "DelftEnergy",
]
CURRENCIES = ["EUR", "USD", "GBP"]

# Ground-truth operational policy mapping per incident type
SCENARIOS = [
    {
        "incident_type": "webhook_timeout",
        "severity": "P2",
        "recommended_action": "retry_with_backoff",
        "requires_idempotency_key": True,
        "retry_allowed": True,
        "max_retries": 5,
        "escalation_team": "payments_backend",
        "summary_tpl": "Retry {provider} webhook delivery with exponential backoff using an idempotency key.",
        "train_templates": [
            "[{ts}] ALERT provider={provider} merchant={merchant} event=payment.captured status=504 Gateway Timeout after 15000ms webhook_id=wh_{id}",
            "Webhook consumer failed for {provider} ({merchant}): ReadTimeoutError while acknowledging invoice.paid ({amount} {ccy}), event_id=evt_{id}",
            "WARN {provider} callback endpoint /webhooks/{provider} returned HTTP 502 Bad Gateway for tx_{id} ({merchant}, {amount} {ccy}).",
            "Integration worker timeout calling {provider} reconciliation hook on {merchant}: upstream socket hang up after 12s, attempt 1/5 (ref={id}).",
        ],
        "eval_templates": [
            "Ops ticket: {provider} webhook notification for {merchant} ({amount} {ccy}, id={id}) timed out with 504 before our API returned 200 OK.",
            "Log dump: POST /api/v2/hooks/{provider} timed out at 15s during settlement callback for {merchant} (event={id}).",
        ],
    },
    {
        "incident_type": "duplicate_charge",
        "severity": "P1",
        "recommended_action": "trigger_idempotent_refund",
        "requires_idempotency_key": True,
        "retry_allowed": False,
        "max_retries": 0,
        "escalation_team": "billing_ops",
        "summary_tpl": "Issue a single idempotent refund for duplicate {provider} charge and alert billing ops.",
        "train_templates": [
            "CRITICAL customer charged twice via {provider} on {merchant}: tx_{id}a and tx_{id}b both settled for {amount} {ccy} within 4 seconds.",
            "[{ts}] Reconciliation mismatch ({provider}): duplicate capture detected for order ord_{id} ({merchant}), double debit {amount} {ccy}.",
            "Support escalation ({merchant}): cardholder reports two identical {provider} charges of {amount} {ccy} on same checkout session cs_{id}.",
            "Ledger alert: idempotency missing on retry caused double charge on {provider} for {merchant} invoice inv_{id} ({amount} {ccy}).",
        ],
        "eval_templates": [
            "Urgent billing alert from {merchant}: customer billed twice in {provider} for {amount} {ccy} under checkout ref_{id}; immediate refund required.",
            "Double-debit anomaly detected in {provider} reconciliation batch for {merchant} ({amount} {ccy} x2, tx={id}).",
        ],
    },
    {
        "incident_type": "payment_failed_3ds",
        "severity": "P3",
        "recommended_action": "notify_customer_3ds",
        "requires_idempotency_key": False,
        "retry_allowed": False,
        "max_retries": 0,
        "escalation_team": "customer_support",
        "summary_tpl": "Notify customer to complete 3DS/SCA authentication for the failed {provider} payment.",
        "train_templates": [
            "INFO {provider} payment_intent pi_{id} declined: authentication_required (3DS2 challenge abandoned by cardholder on {merchant}, {amount} {ccy}).",
            "[{ts}] {provider} checkout failure for {merchant}: PSD2 SCA / 3D Secure verification timed out for {amount} {ccy} (ref={id}).",
            "Card issuer soft decline on {provider} ({merchant}): status=requires_action 3ds_challenge_incomplete amount={amount} {ccy} tx_{id}.",
            "Customer checkout failed on {merchant} via {provider}: Strong Customer Authentication not completed by user (intent={id}).",
        ],
        "eval_templates": [
            "Checkout telemetry ({merchant}): {provider} rejected {amount} {ccy} card payment (id={id}) because user did not finish 3DS bank verification.",
            "PSD2 SCA challenge expired on {provider} for {merchant} order {id} ({amount} {ccy}).",
        ],
    },
    {
        "incident_type": "sepa_settlement_delay",
        "severity": "P3",
        "recommended_action": "escalate_to_payments_ops",
        "requires_idempotency_key": False,
        "retry_allowed": False,
        "max_retries": 0,
        "escalation_team": "billing_ops",
        "summary_tpl": "Escalate delayed {provider} SEPA settlement batch to billing ops for bank trace.",
        "train_templates": [
            "SEPA Direct Debit payout batch_{id} from {provider} for {merchant} ({amount} {ccy}) still pending after T+3 business days.",
            "[{ts}] Treasury notice: {provider} SEPA credit transfer ref_{id} ({amount} {ccy}, {merchant}) not yet credited to settlement IBAN.",
            "Reconciliation delay on {provider}: EUR SEPA payout {id} for {merchant} ({amount} {ccy}) stuck in 'in_transit' beyond SLA.",
            "Merchant {merchant} inquiry: {provider} SEPA settlement {id} ({amount} {ccy}) missed expected clearing window.",
        ],
        "eval_templates": [
            "Finance alert: {provider} SEPA transfer batch_{id} ({amount} {ccy}) for {merchant} has been pending clearing for 4 business days.",
            "Delayed bank settlement reported by {merchant} on {provider} SEPA payout {id} ({amount} {ccy}).",
        ],
    },
    {
        "incident_type": "rate_limit_429",
        "severity": "P2",
        "recommended_action": "retry_with_backoff",
        "requires_idempotency_key": True,
        "retry_allowed": True,
        "max_retries": 4,
        "escalation_team": "payments_backend",
        "summary_tpl": "Throttle calls and retry {provider} API request with exponential backoff after HTTP 429.",
        "train_templates": [
            "[{ts}] ERROR {provider} API returned HTTP 429 Too Many Requests (Retry-After: 8s) during sync job_{id} for {merchant}.",
            "Rate limit exceeded on {provider} REST endpoint /v1/payments for {merchant} (status=429, burst quota hit, req_{id}).",
            "Worker throttled by {provider}: 429 rate_limit_exceeded while fetching invoices for {merchant} ({amount} {ccy}, trace={id}).",
            "High-volume batch sync hit {provider} API rate limit (HTTP 429) on {merchant} tenant (batch={id}).",
        ],
        "eval_templates": [
            "Backend alert: {provider} rejected API polling for {merchant} with HTTP 429 Too Many Requests (job={id}).",
            "Quota throttling error (429) from {provider} during invoice reconciliation for {merchant} (ref={id}).",
        ],
    },
    {
        "incident_type": "signature_mismatch",
        "severity": "P1",
        "recommended_action": "rotate_webhook_secret",
        "requires_idempotency_key": False,
        "retry_allowed": False,
        "max_retries": 0,
        "escalation_team": "payments_backend",
        "summary_tpl": "Reject unverified payload, rotate the {provider} webhook signing secret, and alert backend.",
        "train_templates": [
            "SECURITY ALERT: {provider} webhook HMAC-SHA256 signature verification failed for {merchant} endpoint (event evt_{id}).",
            "[{ts}] Invalid webhook signature header from {provider} on {merchant}: computed digest does not match X-Signature (ref={id}).",
            "CRITICAL {provider} webhook rejected (HTTP 401): signing secret mismatch after key update on {merchant} (wh_{id}).",
            "Webhook middleware dropped {provider} payload evt_{id} for {merchant} due to invalid cryptographic signature.",
        ],
        "eval_templates": [
            "High-priority security alert: {provider} incoming webhook for {merchant} (id={id}) failed HMAC signature check.",
            "All {provider} callbacks for {merchant} are failing 401 Invalid Signature since secret deployment (event={id}).",
        ],
    },
    {
        "incident_type": "subscription_sync_drift",
        "severity": "P2",
        "recommended_action": "resync_subscription_state",
        "requires_idempotency_key": True,
        "retry_allowed": True,
        "max_retries": 3,
        "escalation_team": "payments_backend",
        "summary_tpl": "Run an idempotent subscription state resync against {provider} to fix entitlement drift.",
        "train_templates": [
            "Entitlement drift detected ({merchant}): {provider} subscription sub_{id} is 'active' remotely but marked 'past_due' locally ({amount} {ccy}).",
            "[{ts}] Out-of-order webhook caused subscription state mismatch for {provider} customer {merchant} (sub_{id}: canceled vs active).",
            "Billing sync discrepancy on {provider} ({merchant}): plan upgrade succeeded for {amount} {ccy} but local feature entitlements stayed on Free tier (sub_{id}).",
            "Missed renewal event from {provider}: local DB still shows expired subscription sub_{id} for {merchant}.",
        ],
        "eval_templates": [
            "Support report ({merchant}): customer paid {amount} {ccy} renewal in {provider} (sub_{id}), yet local app entitlement still shows locked/expired.",
            "State desynchronization between local ledger and {provider} for subscription sub_{id} ({merchant}).",
        ],
    },
    {
        "incident_type": "chargeback_dispute",
        "severity": "P1",
        "recommended_action": "open_dispute_evidence",
        "requires_idempotency_key": False,
        "retry_allowed": False,
        "max_retries": 0,
        "escalation_team": "fraud_risk",
        "summary_tpl": "Compile chargeback dispute evidence for {provider} and escalate to fraud & risk team.",
        "train_templates": [
            "URGENT {provider} dispute opened (reason=fraudulent) for {merchant} tx_{id} ({amount} {ccy}), evidence due in 7 days.",
            "[{ts}] Chargeback notification received from {provider}: customer contested {amount} {ccy} payment on {merchant} (dispute dp_{id}).",
            "Risk alert: {provider} initiated chargeback dp_{id} ({amount} {ccy}) for {merchant} with reason_code=product_not_received.",
            "Card network dispute filed via {provider} on {merchant} transaction tx_{id} for {amount} {ccy}; funds temporarily debited.",
        ],
        "eval_templates": [
            "Dispute alert: {provider} flagged a formal chargeback on {merchant} order {id} ({amount} {ccy}, reason=unrecognized_charge).",
            "Fraud/Risk action needed: {provider} chargeback dp_{id} ({amount} {ccy}) opened against {merchant}, response deadline approaching.",
        ],
    },
    {
        "incident_type": "refund_failed",
        "severity": "P2",
        "recommended_action": "escalate_to_payments_ops",
        "requires_idempotency_key": True,
        "retry_allowed": True,
        "max_retries": 2,
        "escalation_team": "billing_ops",
        "summary_tpl": "Escalate failed {provider} refund to billing ops for manual verification and settlement.",
        "train_templates": [
            "[{ts}] ERROR {provider} refund rf_{id} failed for {merchant} ({amount} {ccy}): insufficient_balance in payout account.",
            "Refund execution error on {provider} ({merchant}): original card expired/closed, refund rf_{id} ({amount} {ccy}) returned status=failed.",
            "Billing job failed: {provider} rejected refund request rf_{id} ({amount} {ccy}) for {merchant} with error bank_account_closed.",
            "Automated refund rf_{id} to customer on {merchant} via {provider} failed ({amount} {ccy}); manual payout review required.",
        ],
        "eval_templates": [
            "Refund failure notice: {provider} could not complete {amount} {ccy} refund rf_{id} for {merchant} due to closed destination card.",
            "Ops alert: {provider} refund rf_{id} ({amount} {ccy}) on {merchant} failed with insufficient merchant balance.",
        ],
    },
]


def _make_record(rng: random.Random, scenario: dict, split: str) -> dict:
    provider = rng.choice(PROVIDERS)
    merchant = rng.choice(MERCHANTS_TRAIN if split == "train" else MERCHANTS_EVAL)
    amount = f"{rng.uniform(19.0, 2450.0):.2f}"
    ccy = rng.choice(CURRENCIES)
    ref_id = f"{rng.randint(10000, 99999)}"
    ts = f"2026-11-{rng.randint(10, 30):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:12Z"

    tpl = rng.choice(scenario["train_templates"] if split == "train" else scenario["eval_templates"])
    incident_text = tpl.format(
        ts=ts,
        provider=provider,
        merchant=merchant,
        amount=amount,
        ccy=ccy,
        id=ref_id,
    )

    decision = TriageDecision(
        provider=provider,
        incident_type=scenario["incident_type"],
        severity=scenario["severity"],
        recommended_action=scenario["recommended_action"],
        requires_idempotency_key=scenario["requires_idempotency_key"],
        retry_allowed=scenario["retry_allowed"],
        max_retries=scenario["max_retries"],
        escalation_team=scenario["escalation_team"],
        summary=scenario["summary_tpl"].format(provider=provider),
    )
    return {"incident_text": incident_text, "target": decision.model_dump()}


def build_datasets(train_size: int = 243, eval_size: int = 54, seed: int = 42) -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []

    per_train = train_size // len(SCENARIOS)
    per_eval = eval_size // len(SCENARIOS)

    for sc in SCENARIOS:
        for _ in range(per_train):
            train_rows.append(_make_record(rng, sc, "train"))
        for _ in range(per_eval):
            eval_rows.append(_make_record(rng, sc, "eval"))

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    train_path = DATA_DIR / "train.jsonl"
    eval_path = DATA_DIR / "eval.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")
    return train_path, eval_path


if __name__ == "__main__":
    tp, ep = build_datasets()
    print(f"Generated train={tp} and eval={ep}")
