# Fintech-Ops QLoRA — Mistral-7B Structured Incident Triage & Serving

End-to-end **PyTorch + QLoRA fine-tuning, reproducible evaluation, and FastAPI inference** project adapting **Mistral-7B-Instruct-v0.3** for enterprise fintech payment-operations incident triage (turning noisy webhook alerts and billing logs across Stripe, Mollie, PayPal, Chargebee, Wise, Revolut, Ponto, and Payt into strict, validated Pydantic JSON tool-calling actions).

## Architecture

```mermaid
flowchart LR
    Raw["Raw Payment Webhook / Alert Log"] --> Prompt["Mistral [INST] Prompt Builder"]
    Prompt --> Model["Mistral-7B-Instruct-v0.3 (4-bit NF4) + QLoRA Adapter (r=16, alpha=32)"]
    Model --> Parse["JSON Extractor + Strict Pydantic v2 Validator (extra='forbid')"]
    Parse -->|"Valid"| API["FastAPI /v1/triage Response"]
    Parse -->|"Schema Error"| Retry["Bounded Retry (max 2 attempts)"]
    Retry --> Model
```

## Real Hardware Benchmark (NVIDIA RTX 3060 12GB, CUDA 12.4)

### 1. QLoRA Fine-Tuning Summary (`src/train_qlora.py`)
- **Base Model**: `Mistral-7B-Instruct-v0.3` (`unsloth/mistral-7b-instruct-v0.3-bnb-4bit`, 4-bit NF4 double quantization, `bf16` compute)
- **LoRA Config**: `r=16`, `lora_alpha=32`, `dropout=0.05` across all 7 linear projections (`q/k/v/o_proj`, `gate/up/down_proj`)
- **Trainable Parameters**: `41,943,040 / 7,289,966,592` (**0.575%**)
- **Loss Masking**: Completion-only loss masking (prompt tokens up to `[/INST]` masked with `-100`)
- **Dataset**: 243 training incidents + 54 held-out unseen-phrasing/unseen-merchant evaluation incidents across 9 payment-ops incident categories and 8 providers
- **Training Result**: 2 epochs (62 optimizer steps, `paged_adamw_8bit`, cosine LR `2e-4`), **5.50 GB peak VRAM**, train loss `1.0364 → 0.0001` (avg `0.1086`), held-out eval loss **`0.0001`**, total runtime **8m 22s**.

### 2. Before vs. After Evaluation (`src/evaluate.py`, 27 held-out unseen incidents)

| Metric | Base `Mistral-7B-Instruct-v0.3` (4-bit) | **QLoRA Fine-Tuned `Mistral-7B`** | Delta |
| :--- | :---: | :---: | :---: |
| **JSON Parse Rate** | 88.9% | **96.3%** | +7.4 pp |
| **Strict Pydantic Schema Validity** | 0.0% | **96.3%** | **+96.3 pp** |
| **Incident Type Accuracy** | 0.0% | **96.3%** | **+96.3 pp** |
| **Recommended Action Accuracy** | 0.0% | **96.3%** | **+96.3 pp** |
| **Severity (`P1`/`P2`/`P3`) Accuracy** | 0.0% | **96.3%** | **+96.3 pp** |
| **8-Field Exact Match Average** | 0.0% | **96.3%** | **+96.3 pp** |
| **Latency p50 / p95 (RTX 3060)** | 6444 ms / 6997 ms | 7248 ms / 7548 ms | +804 ms |
| **Peak Inference VRAM** | 4.01 GB | **4.17 GB** | +0.16 GB |

> **Key takeaway**: Zero-shot `Mistral-7B-Instruct-v0.3` emits syntactically valid JSON 88.9% of the time, but fails 100% of strict enterprise Pydantic enum/policy checks due to schema drift and hallucinated keys. Completion-only QLoRA fine-tuning lifts strict schema compliance and 8-field exact match from **0.0% → 96.3%** with only **+0.16 GB** VRAM overhead.

## Quickstart

```bash
# 1. Generate train/eval JSONL datasets
python -m src.build_dataset

# 2. Run 4-bit QLoRA fine-tuning on GPU
python -m src.train_qlora --epochs 2 --lora-r 16 --lora-alpha 32

# 3. Run reproducible Base vs. Fine-Tuned evaluation
python -m src.evaluate --limit 27

# 4. Serve fine-tuned adapter via FastAPI
LOAD_MODEL=true uvicorn src.serve:app --host 0.0.0.0 --port 8080

# 5. Run unit tests
pytest -v
```
