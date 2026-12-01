from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.schema import TriageDecision, build_prompt_prefix, parse_and_validate_decision

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.getenv("BASE_MODEL_ID", "unsloth/mistral-7b-instruct-v0.3-bnb-4bit")
DEFAULT_ADAPTER = os.getenv("LORA_ADAPTER_DIR", str(ROOT / "artifacts" / "lora-adapter"))
LOAD_MODEL = os.getenv("LOAD_MODEL", "false").lower() == "true"


class TriageRequest(BaseModel):
    incident_text: str = Field(..., min_length=10, max_length=4000)
    max_new_tokens: int = Field(default=180, ge=32, le=512)


class TriageResponse(BaseModel):
    decision: TriageDecision
    model_mode: str
    latency_ms: float
    attempts: int = 1


class ModelRuntime:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.mode = "mock"

    def load(self) -> None:
        if not LOAD_MODEL:
            self.mode = "mock"
            return
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL,
            quantization_config=bnb,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        adapter_path = Path(DEFAULT_ADAPTER)
        if adapter_path.exists():
            self.model = PeftModel.from_pretrained(base, str(adapter_path))
            self.mode = "mistral-7b-qlora"
        else:
            self.model = base
            self.mode = "mistral-7b-base"
        self.model.eval()

    def predict(self, incident_text: str, max_new_tokens: int = 180) -> tuple[TriageDecision, int]:
        if self.model is None or self.tokenizer is None:
            # Deterministic lightweight fallback for CI / CPU unit testing when LOAD_MODEL=false
            low = incident_text.lower()
            provider = next((p for p in ("stripe", "mollie", "paypal", "chargebee", "wise", "revolut", "ponto", "payt") if p in low), "unknown")
            if "429" in low or "rate limit" in low:
                return (
                    TriageDecision(
                        provider=provider,
                        incident_type="rate_limit_429",
                        severity="P2",
                        recommended_action="retry_with_backoff",
                        requires_idempotency_key=True,
                        retry_allowed=True,
                        max_retries=4,
                        escalation_team="payments_backend",
                        summary=f"Throttle calls and retry {provider} request with backoff after HTTP 429.",
                    ),
                    1,
                )
            return (
                TriageDecision(
                    provider=provider,
                    incident_type="webhook_timeout",
                    severity="P2",
                    recommended_action="retry_with_backoff",
                    requires_idempotency_key=True,
                    retry_allowed=True,
                    max_retries=5,
                    escalation_team="payments_backend",
                    summary=f"Retry {provider} webhook delivery with idempotency key and backoff.",
                ),
                1,
            )

        import torch

        prompt = build_prompt_prefix(incident_text)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        last_err = ""
        for attempt in (1, 2):
            with torch.inference_mode():
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=(attempt > 1),
                    temperature=0.2 if attempt > 1 else None,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
            raw = self.tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            _, valid, decision, err = parse_and_validate_decision(raw)
            if valid and decision is not None:
                return decision, attempt
            last_err = err
        raise ValueError(f"Model output failed strict Pydantic validation after 2 attempts: {last_err}")


runtime = ModelRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(title="Fintech-Ops Mistral-7B QLoRA Triage Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_mode": runtime.mode}


@app.get("/v1/schema")
def get_schema():
    return TriageDecision.model_json_schema()


@app.post("/v1/triage", response_model=TriageResponse)
def triage(req: TriageRequest):
    t0 = time.perf_counter()
    try:
        decision, attempts = runtime.predict(req.incident_text, max_new_tokens=req.max_new_tokens)
    except Exception as exc:
        raise HTTPException(502, str(exc))
    return TriageResponse(
        decision=decision,
        model_mode=runtime.mode,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        attempts=attempts,
    )
