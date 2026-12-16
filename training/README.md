# Подготовка к LoRA / QLoRA

## Выбранная базовая модель

Стартовый checkpoint: https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct. На карточке Hugging Face указана лицензия Apache-2.0. Перед публикацией адаптера повторно проверьте карточку и LICENSE конкретного checkpoint.

Это 1.5B instruct-модель, выбранная как реалистичная стартовая база для ограниченных бесплатных GPU, а не как самая мощная модель семейства.

## Состав pipeline

- requirements.txt — диапазоны зависимостей.
- train_lora.py — QLoRA/LoRA baseline с loss только на ответе assistant.
- ../scripts/prepare_dataset.py — воспроизводимый split на train и validation.
- ../evaluation/run_smoke_test.py — ручная проверка генерации.
- CodePilot_Colab.ipynb — notebook для запуска из браузера телефона.

## Запуск в Colab с телефона

1. Открой notebook из GitHub или загрузи CodePilot_Colab.ipynb в Google Colab.
2. В меню Runtime выбери доступный GPU runtime, если он выдан аккаунту.
3. Выполни ячейки сверху вниз. Notebook клонирует репозиторий, валидирует JSONL, создаст split и запустит тренировку.
4. После обучения запусти smoke test и скачай архив адаптера из Colab.

Бесплатная GPU может быть недоступна, ограничена по времени или отключена платформой. Если GPU нет, обучение не начнётся; скрипт не запускает тяжёлую CPU-тренировку автоматически.

## Ручной запуск

~~~bash
python scripts/validate_dataset.py data/programming_ru_100.jsonl
python scripts/prepare_dataset.py --input data/programming_ru_100.jsonl --output-dir data/splits
python -m pip install -r training/requirements.txt
python training/train_lora.py --qlora --epochs 2 --max-length 1024 --batch-size 1 --grad-accum 8
python evaluation/run_smoke_test.py --adapter output/codepilot-qwen-coder-lora
~~~

Установи совместимую сборку PyTorch для своей CUDA-среды до установки остальных пакетов. Точные параметры зависят от GPU и доступной памяти.

## Методика и ограничения

- Каждая запись содержит chat messages; tokenizer использует chat template базовой модели.
- Loss считается только на токенах последнего сообщения assistant, а system/user prompt замаскированы.
- Split детерминированный; validation не используется как train.
- Набор из 100 примеров подходит для проверки pipeline, но не гарантирует заметного улучшения модели.
- Smoke prompts — ручной качественный тест, не официальный benchmark. Для релиза нужен отдельный held-out набор и оценка корректности кода через тесты.
- Выход обучения — PEFT adapter. Для запуска ему нужна совместимая базовая модель.
- Не загружай API-токены, пароли и личные данные в Git или notebook.
- Не публикуй адаптер, пока обучение действительно не завершилось и model card не заполнена реальными параметрами запуска.
