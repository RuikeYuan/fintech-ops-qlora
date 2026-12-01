from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.schema import build_prompt_prefix, parse_and_validate_decision

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"

STRUCTURED_FIELDS = (
    "provider",
    "incident_type",
    "severity",
    "recommended_action",
    "requires_idempotency_key",
    "retry_allowed",
    "max_retries",
    "escalation_team",
)


def _evaluate_loaded_model(model, tokenizer, rows: list[dict], max_new_tokens: int = 180) -> dict:
    model.eval()
    json_ok = 0
    schema_ok = 0
    action_ok = 0
    severity_ok = 0
    incident_ok = 0
    field_hits = 0
    field_total = len(rows) * len(STRUCTURED_FIELDS)
    latencies_ms: list[float] = []
    samples_preview: list[dict] = []

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for idx, row in enumerate(rows):
            prompt = build_prompt_prefix(row["incident_text"])
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            t0 = time.perf_counter()
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            raw_out = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            j_ok, s_ok, decision, err = parse_and_validate_decision(raw_out)
            if j_ok:
                json_ok += 1
            if s_ok and decision is not None:
                schema_ok += 1
                pred = decision.model_dump()
                gold = row["target"]
                if pred["recommended_action"] == gold["recommended_action"]:
                    action_ok += 1
                if pred["severity"] == gold["severity"]:
                    severity_ok += 1
                if pred["incident_type"] == gold["incident_type"]:
                    incident_ok += 1
                for f in STRUCTURED_FIELDS:
                    if pred[f] == gold[f]:
                        field_hits += 1

            if idx < 3:
                samples_preview.append(
                    {
                        "incident": row["incident_text"],
                        "raw_output": raw_out[:320],
                        "schema_valid": s_ok,
                        "error": err,
                    }
                )

    n = max(1, len(rows))
    lat_sorted = sorted(latencies_ms)
    p50 = round(statistics.median(lat_sorted), 1) if lat_sorted else 0.0
    p95 = round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 1) if lat_sorted else 0.0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    return {
        "eval_count": len(rows),
        "json_parse_rate_pct": round(100.0 * json_ok / n, 1),
        "schema_valid_rate_pct": round(100.0 * schema_ok / n, 1),
        "incident_type_acc_pct": round(100.0 * incident_ok / n, 1),
        "action_acc_pct": round(100.0 * action_ok / n, 1),
        "severity_acc_pct": round(100.0 * severity_ok / n, 1),
        "field_exact_match_pct": round(100.0 * field_hits / max(1, field_total), 1),
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "peak_vram_gb": peak_vram,
        "samples_preview": samples_preview,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", default=str(ROOT / "artifacts" / "lora-adapter"))
    parser.add_argument("--eval-file", default=str(ROOT / "data" / "eval.jsonl"))
    parser.add_argument("--limit", type=int, default=27)
    parser.add_argument("--out-file", default=str(ROOT / "artifacts" / "eval_results.json"))
    args = parser.parse_args()

    rows = [json.loads(ln) for ln in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = rows[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    print(f"Loading base model {args.model_id} for before-vs-after evaluation on {len(rows)} held-out incidents...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    print("Evaluating BASE Mistral-7B-Instruct-v0.3...")
    base_metrics = _evaluate_loaded_model(base_model, tokenizer, rows)
    print("BASE METRICS:", json.dumps({k: v for k, v in base_metrics.items() if k != "samples_preview"}, indent=2))

    adapter_path = Path(args.adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter not found at {adapter_path}. Run src/train_qlora.py first.")

    print(f"Loading QLoRA adapter from {adapter_path} and evaluating FINE-TUNED model...")
    ft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    ft_metrics = _evaluate_loaded_model(ft_model, tokenizer, rows)
    print("FINE-TUNED METRICS:", json.dumps({k: v for k, v in ft_metrics.items() if k != "samples_preview"}, indent=2))

    report = {
        "model_id": args.model_id,
        "adapter_dir": str(adapter_path),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "base": base_metrics,
        "finetuned_qlora": ft_metrics,
    }
    Path(args.out_file).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {args.out_file}")


if __name__ == "__main__":
    main()
