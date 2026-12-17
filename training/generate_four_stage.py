#!/usr/bin/env python3
"""Generate reviewed four-section programming answers with the existing CodePilot adapter.

This creates summaries suitable for user-facing answers; it does not train the model.
"""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SECTIONS = (
    "## 1. Анализ задачи",
    "## 2. План решения",
    "## 3. Проверка решения",
    "## 4. Итоговое решение",
)

SYSTEM = """Ты — CodePilot AI, ассистент по программированию.
Подготовь полезный, точный ответ пользователю в четырёх разделах:
## 1. Анализ задачи — кратко сформулируй требования, язык и ограничения.
## 2. План решения — перечисли конкретные шаги реализации.
## 3. Проверка решения — проверь типы, граничные случаи, ошибки и совместимость; предложи конкретные тесты. Не утверждай, что запускал код.
## 4. Итоговое решение — дай исправленный полный код и кратко объясни использование.
Не раскрывай скрытые внутренние рассуждения. Показывай только краткие проверяемые выводы.
Не выдумывай API, результаты запуска или требования. Если в исходном ответе есть ошибка, исправь её."""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/content/Hhh/data/programming_ru_100.jsonl")
    parser.add_argument("--adapter", default="/content/drive/MyDrive/CodePilot/codepilot-qwen-lora")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--output", default="/content/Hhh/data/four_stage_all.jsonl")
    parser.add_argument("--max-input", type=int, default=1200)
    parser.add_argument("--max-new-tokens", type=int, default=700)
    args = parser.parse_args()

    source = Path(args.source)
    adapter = Path(args.adapter)
    output = Path(args.output)
    if not source.is_file():
        raise FileNotFoundError(f"Исходный датасет не найден: {source}")
    if not adapter.is_dir():
        raise FileNotFoundError(f"Старый адаптер не найден: {adapter}")
    if not torch.cuda.is_available():
        raise RuntimeError("Нужен GPU runtime в Colab: Среда выполнения → Сменить среду выполнения → T4 GPU.")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quant, device_map="auto",
        torch_dtype=torch.float16, trust_remote_code=False
    )
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    model.eval()

    raw_records = []
    with source.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            messages = item.get("messages", [])
            user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
            reference = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "assistant"), "")
            if not user or not reference:
                print(f"Пропуск строки {line_no}: нет user/assistant")
                continue
            raw_records.append((user, reference))

    generated = []
    failed = []
    for index, (user, reference) in enumerate(raw_records, 1):
        prompt_messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": (
                f"Задача пользователя:\n{user}\n\n"
                f"Исходный ответ для проверки и улучшения (это черновик, не считай его автоматически правильным):\n{reference}\n\n"
                "Составь самостоятельный точный ответ строго с четырьмя указанными разделами."
            )},
        ]
        prompt = tokenizer.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=args.max_input
        ).to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        missing = [heading for heading in SECTIONS if heading not in answer]
        if missing or len(answer) < 180:
            failed.append({"index": index, "user": user, "missing_sections": missing, "answer": answer})
            print(f"[{index}/{len(raw_records)}] ПРОПУСК: ответ не прошёл проверку структуры")
            continue

        generated.append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]})
        print(f"[{index}/{len(raw_records)}] OK")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in generated:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    failed_path = output.with_name("four_stage_rejected.jsonl")
    with failed_path.open("w", encoding="utf-8") as handle:
        for record in failed:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\nГЕНЕРАЦИЯ ЗАВЕРШЕНА")
    print(f"Успешно: {len(generated)} из {len(raw_records)}")
    print(f"Отклонено: {len(failed)}")
    print(f"Данные: {output}")
    print(f"Отклонённые ответы: {failed_path}")
    if len(generated) < 20:
        raise SystemExit("Слишком мало качественных записей. Не запускайте обучение; проверьте отклонённые ответы.")

if __name__ == "__main__":
    main()
