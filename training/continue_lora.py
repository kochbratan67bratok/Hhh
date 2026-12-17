#!/usr/bin/env python3
"""Continue training an existing CodePilot PEFT adapter on four-section JSONL."""
import argparse
import inspect
import json
from pathlib import Path

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    Trainer, TrainingArguments,
)

def read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            messages = json.loads(raw).get("messages")
            if not isinstance(messages, list) or len(messages) < 3 or messages[-1].get("role") != "assistant":
                raise ValueError(f"{path}:{line_no}: неверная структура messages")
            answer = messages[-1].get("content", "")
            required = ("## 1. Анализ задачи", "## 2. План решения", "## 3. Проверка решения", "## 4. Итоговое решение")
            if any(section not in answer for section in required):
                raise ValueError(f"{path}:{line_no}: отсутствует один из четырёх разделов")
            records.append(messages)
    if not records:
        raise ValueError(f"Нет записей в {path}")
    return records

def encode(messages, tokenizer, max_length):
    prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if isinstance(prompt_ids, torch.Tensor):
        prompt_ids = prompt_ids.tolist()
    if isinstance(full_ids, torch.Tensor):
        full_ids = full_ids.tolist()
    if len(full_ids) <= len(prompt_ids) or len(prompt_ids) >= max_length:
        return None
    full_ids = full_ids[:max_length]
    labels = [-100] * min(len(prompt_ids), len(full_ids))
    labels.extend(full_ids[len(labels):])
    if not any(token != -100 for token in labels):
        return None
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}

class Collator:
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id
    def __call__(self, features):
        size = max(len(x["input_ids"]) for x in features)
        ids, masks, labels = [], [], []
        for x in features:
            pad = size - len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * pad)
            masks.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default="/content/drive/MyDrive/CodePilot/codepilot-qwen-lora")
    parser.add_argument("--train", default="/content/Hhh/data/four_stage_train.jsonl")
    parser.add_argument("--validation", default="/content/Hhh/data/four_stage_validation.jsonl")
    parser.add_argument("--output", default="/content/drive/MyDrive/CodePilot/codepilot-qwen-4stage-lora")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.00005)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Нужен GPU runtime Colab.")
    adapter = Path(args.adapter)
    if not adapter.is_dir():
        raise FileNotFoundError(f"Не найден старый адаптер: {adapter}")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Папка результата уже существует и не пуста: {output}. Выберите новый --output; старые файлы не перезаписываются.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        trust_remote_code=False,
    )
    base = prepare_model_for_kbit_training(base)
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_records = read_jsonl(args.train)
    val_records = read_jsonl(args.validation)
    train_data = [x for m in train_records if (x := encode(m, tokenizer, args.max_length)) is not None]
    val_data = [x for m in val_records if (x := encode(m, tokenizer, args.max_length)) is not None]
    if not train_data or not val_data:
        raise SystemExit("После токенизации не осталось обучающих или проверочных примеров.")

    common = dict(
        output_dir=str(output), num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        logging_steps=2, save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, gradient_checkpointing=True,
        max_grad_norm=1.0, warmup_ratio=0.05, lr_scheduler_type="cosine",
        report_to="none",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit", remove_unused_columns=False,
    )
    signature = inspect.signature(TrainingArguments.__init__).parameters
    common["eval_strategy" if "eval_strategy" in signature else "evaluation_strategy"] = "epoch"
    trainer = Trainer(
        model=model, args=TrainingArguments(**common),
        train_dataset=train_data, eval_dataset=val_data,
        data_collator=Collator(tokenizer),
    )
    trainer.train()
    output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    print(f"Новый адаптер сохранён: {output}")
    print("Старый адаптер не изменялся.")

if __name__ == "__main__":
    main()
