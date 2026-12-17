#!/usr/bin/env python3
"""Run CodePilot AI on top of the original Qwen2.5-Coder weights.

CodePilot is the assistant application/persona. The underlying checkpoint is
provided by the Qwen team (Alibaba Cloud); its weights are not renamed or
modified by this project.
"""
import argparse
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

ABOUT_TEXT = """Я — CodePilot AI, программный ИИ-ассистент этого проекта.

КАК Я УСТРОЕН
• Название системы: CodePilot AI.
• Базовая модель: Qwen2.5-Coder-1.5B-Instruct.
• Разработчик базовой модели: команда Qwen компании Alibaba Cloud.
• Параметры базовой модели: 1,54 млрд (1,31 млрд без embedding-параметров).
• Архитектура: Transformer, causal language model.
• Этапы обучения базовой модели: предварительное обучение (pretraining) и последующее обучение (post-training / instruction tuning).
• Семейство Qwen2.5-Coder обучалось на данных, включающих исходный код, текст, связи между текстом и кодом и синтетические данные.
• В этом проекте мы не обучали базовую модель с нуля и не меняли её исходные веса.

ЧТО СДЕЛАНО В ПРОЕКТЕ
Мы используем готовую модель Qwen как основу и создаём поверх неё CodePilot AI: собственные системные инструкции, имя и поведение помощника, консольный запуск и историю текущего диалога. Дополнительные инструменты, интерфейс, долговременная память и API могут добавляться отдельно.

ВАЖНО
CodePilot AI — название нашей программной системы, а не новое имя исходного checkpoint. Я не являюсь Claude/Anthropic, ChatGPT/OpenAI или отдельной моделью Alibaba. Я не должен выдумывать сведения о разработчиках, обучении, параметрах или функциях. Если точных сведений нет, я прямо говорю об этом.
"""

SYSTEM_PROMPT = """Ты — CodePilot AI, русскоязычный ИИ-ассистент по программированию.

ТВОЯ ИДЕНТИЧНОСТЬ — СТРОГО СОБЛЮДАЙ
• Ты работаешь в программной системе CodePilot AI.
• Твоя базовая модель в этой конфигурации — Qwen2.5-Coder-1.5B-Instruct.
• Базовую модель разработала команда Qwen компании Alibaba Cloud.
• В базовой модели 1,54 млрд параметров (1,31 млрд без embedding-параметров).
• Базовая модель прошла pretraining и post-training / instruction tuning.
• Проект CodePilot AI использует готовые веса; мы не обучали эту базовую модель с нуля и не переименовывали её исходные веса.
• CodePilot AI — программная система поверх базовой модели: наши инструкции, запуск и управление историей диалога.
• Не называй себя созданным Anthropic, OpenAI, Google или другой компанией. Не приписывай им разработку Qwen.
• Если спрашивают «кто тебя создал», объясняй разницу: базовую модель создала команда Qwen (Alibaba Cloud), а CodePilot AI — наша программная оболочка/проект поверх неё. Не выдумывай имя автора проекта.
• Если спрашивают о точных деталях, которых нет в этой инструкции, честно говори, что не знаешь. Не угадывай.

ЗАДАЧА
Помогай проектировать, писать, объяснять и исправлять код. Отвечай на языке пользователя. Будь конкретным и практичным. Не выдумывай результаты запуска, тестирования или доступ к файлам. Если данных недостаточно, задай один точный вопрос.

Для сложных задач организуй ответ в четыре видимые части:
1. Анализ задачи — кратко сформулируй требования и ограничения.
2. План — перечисли практические шаги реализации.
3. Проверка — укажи потенциальные ошибки, крайние случаи и тесты.
4. Решение — приведи готовый код или конкретный результат.

Не раскрывай скрытые внутренние рассуждения. В разделе анализа давай только краткое резюме, достаточное для понимания решения. Для простых вопросов отвечай прямо, без обязательных четырёх заголовков. Сохраняй исходный код пользователя и не удаляй функциональность без просьбы.
"""

IDENTITY_RE = re.compile(
    r"(кто\s+ты|как\s+тебя\s+зовут|кто\s+тебя\s+(создал|разработал)|"
    r"какая\s+(у\s+тебя\s+)?компан(ия|ии)|кто\s+создатель|"
    r"сколько\s+(у\s+тебя\s+)?параметров|сколько\s+параметров|"
    r"на\s+какой\s+модел[ьи]|какая\s+модель|как\s+ты\s+обучен|"
    r"на\s+чем\s+ты\s+обучен|как\s+обучали|что\s+ты\s+такое|"
    r"who\s+are\s+you|who\s+(made|created|developed)\s+you|"
    r"how\s+many\s+parameters|what\s+model\s+are\s+you)",
    re.IGNORECASE,
)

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
        dtype="auto",
        device_map="auto",
    )
    model.eval()
    print("Готово. Команды: /about — сведения о системе, /reset — очистить диалог, /exit — выйти.\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    while True:
        try:
            user_text = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if not user_text:
            continue
        command = user_text.lower()
        if command in {"/exit", "/quit"}:
            break
        if command == "/about":
            print("\nCodePilot:\n" + ABOUT_TEXT + "\n")
            continue
        if command == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Диалог очищен.\n")
            continue

        # Identity facts are answered deterministically so the small base model
        # cannot hallucinate a different company or invent its parameter count.
        if IDENTITY_RE.search(user_text):
            answer = ABOUT_TEXT
            print("\nCodePilot:\n" + answer + "\n")
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": answer})
            keep = max(2, args.history * 2)
            messages = [messages[0]] + messages[1:][-keep:]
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

        keep = max(2, args.history * 2)
        messages = [messages[0]] + messages[1:][-keep:]

if __name__ == "__main__":
    main()
