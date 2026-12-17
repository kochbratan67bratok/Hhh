# CodePilot AI — запуск без обучения

CodePilot использует готовые веса `Qwen/Qwen2.5-Coder-1.5B-Instruct`.
Никакого fine-tuning при запуске нет: базовый checkpoint загружается с
Hugging Face и не изменяется. Наш слой CodePilot — это системная инструкция,
управление историей диалога и интерфейс запуска.

## Установка

Python 3.10+ рекомендуется.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r inference/requirements.txt
```

В Windows активация окружения:

```powershell
.venv\Scripts\Activate.ps1
```

## Запуск

Из корня репозитория:

```bash
python inference/chat.py
```

При первом запуске Transformers скачает checkpoint с Hugging Face.

## Подключение обученного адаптера

При запуске приложение автоматически ищет LoRA-адаптер в следующих местах (сначала более новый):
- `/content/drive/MyDrive/CodePilot/codepilot-qwen-4stage-lora`
- `/content/drive/MyDrive/CodePilot/codepilot-qwen-lora`
- `/content/Hhh/output/codepilot-qwen-coder-lora`
- `output/codepilot-qwen-coder-lora`

В консоли должно появиться сообщение `LoRA-адаптер CodePilot подключён`. Если адаптер не найден, программа явно предупредит, что работает базовая модель без дообучения.

Можно задать путь вручную:

```bash
python inference/chat.py --adapter "/путь/к/адаптеру"
```

Для намеренного запуска только базовой модели используй `--base-only`.
По умолчанию генерация детерминированная (`temperature=0`) — это обычно удобнее для повторяемых ответов с кодом.
Для изменения размера модели:

```bash
python inference/chat.py --model Qwen/Qwen2.5-Coder-3B-Instruct
```

В чате доступна только команда `/exit` — завершить программу.

## Требования к ресурсам

1.5B — небольшой checkpoint, но ему всё равно нужна память для весов,
контекста и генерации. На GPU запуск обычно быстрее. На CPU он может работать
медленно. `device_map="auto"` выбирает доступное размещение автоматически.

## Важно

- Это не новая модель, обученная с нуля, а приложение CodePilot поверх Qwen.
- Исходные веса Qwen не редактируются.
- Системная инструкция задаёт стиль и формат, но не гарантирует идеального
  выполнения четырёх этапов на каждом запросе.
- Перед распространением проверьте лицензию и требования карточки выбранного
  checkpoint. Указывайте Qwen как базовую модель.
- Не помещайте API-ключи, пароли и личные данные в репозиторий.
