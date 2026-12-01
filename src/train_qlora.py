from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from src.schema import TriageDecision, build_training_sample

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"


class CompletionOnlyDataset(Dataset):
    """Masks prompt tokens with -100 so QLoRA loss optimizes purely on structured JSON output tokens."""

    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 512) -> None:
        self.samples: list[dict[str, list[int]]] = []
        lines = [ln.strip() for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in lines:
            row = json.loads(ln)
            decision = TriageDecision.model_validate(row["target"])
            prefix, completion = build_training_sample(row["incident_text"], decision)

            prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
            comp_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
            input_ids = (prefix_ids + comp_ids)[:max_length]
            labels = ([-100] * len(prefix_ids) + comp_ids)[:max_length]
            attention_mask = [1] * len(input_ids)
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": attention_mask,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_token_id] * pad)
            attention_mask.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def train(args: argparse.Namespace) -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for QLoRA fine-tuning."
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Using GPU: {gpu_name} | CUDA: {torch.version.cuda} | Model: {args.model_id}")

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    train_ds = CompletionOnlyDataset(Path(args.train_file), tokenizer, max_length=args.max_length)
    eval_ds = CompletionOnlyDataset(Path(args.eval_file), tokenizer, max_length=args.max_length)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_bf16_supported()

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        optim="paged_adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=0.3,
        report_to="none",
        seed=42,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )

    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train()
    eval_result = trainer.evaluate()

    adapter_dir = out_dir / "lora-adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    elapsed = round(time.time() - t0, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    metrics = {
        "model_id": args.model_id,
        "gpu": gpu_name,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_result["eval_loss"]), 4),
        "peak_vram_gb": peak_vram_gb,
        "elapsed_seconds": elapsed,
        "adapter_path": str(adapter_dir),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE:", json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--train-file", default=str(ROOT / "data" / "train.jsonl"))
    parser.add_argument("--eval-file", default=str(ROOT / "data" / "eval.jsonl"))
    parser.add_argument("--output-dir", default=str(ROOT / "artifacts"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
