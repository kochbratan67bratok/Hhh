#!/usr/bin/env python3
"""Small, reproducible QLoRA/LoRA baseline for chat JSONL datasets."""
import argparse
import inspect
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


def read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            item = json.loads(raw)
            messages = item.get("messages")
            if not isinstance(messages, list) or len(messages) < 3:
                raise ValueError(f"{path}:{line_no}: invalid messages")
            if messages[-1].get("role") != "assistant":
                raise ValueError(f"{path}:{line_no}: final message must be assistant")
            records.append(messages)
    if not records:
        raise ValueError(f"No conversations found in {path}")
    return records


def encode_conversation(messages, tokenizer, max_length):
    # The prefix ends at the assistant generation marker. Only assistant tokens
    # contribute to loss; prompt/system tokens are masked with -100.
    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True
    )
    full_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    if isinstance(prompt_ids, torch.Tensor):
        prompt_ids = prompt_ids.tolist()
    if isinstance(full_ids, torch.Tensor):
        full_ids = full_ids.tolist()
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("Assistant response produced no trainable tokens")
    if len(prompt_ids) >= max_length:
        return None
    full_ids = full_ids[:max_length]
    labels = [-100] * min(len(prompt_ids), len(full_ids))
    labels.extend(full_ids[len(labels):])
    if not any(token != -100 for token in labels):
        return None
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


class ChatCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        max_len = max(len(item["input_ids"]) for item in features)
        pad_id = self.tokenizer.pad_token_id
        input_ids, attention_mask, labels = [], [], []
        for item in features:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad)
            attention_mask.append(item["attention_mask"] + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--train", default="data/splits/train.jsonl")
    parser.add_argument("--validation", default="data/splits/validation.jsonl")
    parser.add_argument("--output", default="output/codepilot-qwen-coder-lora")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--qlora", action="store_true", help="Load the base model in 4-bit NF4.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow slow full-precision CPU experiments.")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit(
            "No CUDA GPU detected. For practical training use a free/paid cloud GPU; "
            "CPU training is disabled by default. Pass --allow-cpu only for tiny smoke tests."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    if args.qlora:
        if not torch.cuda.is_available():
            raise SystemExit("--qlora requires a CUDA GPU.")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_bf16_supported() else torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto" if torch.cuda.is_available() else None,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32),
        trust_remote_code=False,
    )
    if args.qlora:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
    )
    model = get_peft_model(model, lora)
    # With gradient checkpointing, ensure the embedding outputs require grads.
    # Otherwise reentrant checkpointing can detach the graph before LoRA layers.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_records = read_jsonl(args.train)
    validation_records = read_jsonl(args.validation)
    train_data = [
        item for messages in train_records
        if (item := encode_conversation(messages, tokenizer, args.max_length)) is not None
    ]
    validation_data = [
        item for messages in validation_records
        if (item := encode_conversation(messages, tokenizer, args.max_length)) is not None
    ]
    if not train_data or not validation_data:
        raise SystemExit("No usable train/validation examples after tokenization.")

    common = dict(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=True,
        max_grad_norm=1.0,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        remove_unused_columns=False,
    )
    signature = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in signature:
        common["eval_strategy"] = "epoch"
    else:
        common["evaluation_strategy"] = "epoch"

    training_args = TrainingArguments(**common)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=validation_data,
        data_collator=ChatCollator(tokenizer),
    )
    trainer.train()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(f"Adapter saved to: {output.resolve()}")
    print("This output is a PEFT adapter, not a standalone copy of the base model.")


if __name__ == "__main__":
    main()
