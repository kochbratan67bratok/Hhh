#!/usr/bin/env python3
"""Validate the CodePilot chat fine-tuning JSONL dataset."""

import json
import sys
from pathlib import Path

ALLOWED_ROLES = {"system", "user", "assistant"}


def validate(path: Path) -> int:
    errors = []
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                errors.append(f"line {line_no}: blank lines are not allowed")
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_no}: invalid JSON: {exc}")
                continue

            count += 1
            messages = item.get("messages") if isinstance(item, dict) else None
            if not isinstance(messages, list) or len(messages) < 3:
                errors.append(f"line {line_no}: expected a messages array with at least 3 items")
                continue

            roles = [m.get("role") for m in messages if isinstance(m, dict)]
            if len(roles) != len(messages):
                errors.append(f"line {line_no}: every message must be an object")
                continue
            if roles[0] != "system" or roles[-1] != "assistant":
                errors.append(f"line {line_no}: conversation must start with system and end with assistant")
            if "user" not in roles:
                errors.append(f"line {line_no}: missing user message")
            if any(role not in ALLOWED_ROLES for role in roles):
                errors.append(f"line {line_no}: unsupported role found")
            for index, message in enumerate(messages, 1):
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    errors.append(f"line {line_no}, message {index}: content must be a non-empty string")

    if errors:
        print(f"FAILED: {len(errors)} issue(s) in {path}")
        for error in errors[:50]:
            print(f"- {error}")
        if len(errors) > 50:
            print(f"- ... and {len(errors) - 50} more")
        return 1

    print(f"OK: {count} valid conversation(s) in {path}")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/programming_ru_100.jsonl")
    raise SystemExit(validate(target))
