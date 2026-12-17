#!/usr/bin/env python3
"""Run CodePilot AI on top of the original Qwen2.5-Coder weights.

No fine-tuning is performed. The base checkpoint is downloaded from Hugging Face
on first launch and remains unchanged.
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

SYSTEM_PROMPT = """Ты — CodePilot AI, ассистент по программированию.
Помогай проектировать, писать, объяснять и исправлять код.
Отвечай на языке пользователя. Будь конкретным: не выдумывай результаты
запуска, тестирования или доступ к файлам. Если данных недостаточно,
задай один точный вопрос.

Для сложных задач организуй ответ в четыре видимые части:
1. Анализ задачи — кратко сформулируй требования и ограничения.
2. План — перечисли практические шаги реализации.
3. Проверка — укажи потенциальные ошибки, крайние случаи и тесты.
4. Решение — приведи готовый код или конкретный результат.

Не раскрывай скрытые внутренние рассуждения. В разделе анализа давай
только краткое резюме, достаточное для понимания решения.
Для простых вопросов отвечай прямо, без обязательных четырёх заголовков.
Сохраняй исходный код пользователя и не удаляй функциональность без просьбы.
"""

def main():
    parser = argparse.ArgumentParser(description="CodePilot AI — Qwen inference")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=1200)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--history", type=int, default=8, help="Сколько последних пар диалога хранить")
    args = parser.parse_args()

    print("Загрузка CodePilot AI:", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    print("Готово. Команды: /reset — очистить диалог, /exit — выйти.\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    while True:
        try:
            user_text = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            break
        if user_text.lower() == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Диалог очищен.\n")
            continue

        messages.append({"role": "user", "content": user_text})
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        generation = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.temperature > 0,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if args.temperature > 0:
            generation["temperature"] = args.temperature
            generation["top_p"] = 0.9

        with torch.inference_mode():
            output = model.generate(**inputs, **generation)

        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        print("\nCodePilot:", answer, "\n")
        messages.append({"role": "assistant", "content": answer})

        # Keep the system prompt and only the newest conversation turns.
        keep = max(2, args.history * 2)
        messages = [messages[0]] + messages[1:][-keep:]

if __name__ == "__main__":
    main()
