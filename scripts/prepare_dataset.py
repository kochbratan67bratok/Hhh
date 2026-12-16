#!/usr/bin/env python3
"""Validate, de-duplicate and split a chat JSONL dataset deterministically."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def load_records(path: Path):
    records, fingerprints = [], set()
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.strip():
                raise ValueError(f"{path}:{line_no}: blank line")
            item = json.loads(raw)
            messages = item.get("messages") if isinstance(item, dict) else None
            if not isinstance(messages, list) or len(messages) < 3:
                raise ValueError(f"{path}:{line_no}: messages must contain at least 3 items")
            if messages[0].get("role") != "system" or messages[-1].get("role") != "assistant":
                raise ValueError(f"{path}:{line_no}: expected system first and assistant last")
            if not any(m.get("role") == "user" for m in messages):
                raise ValueError(f"{path}:{line_no}: missing user message")
            if any(m.get("role") not in {"system", "user", "assistant"} for m in messages):
                raise ValueError(f"{path}:{line_no}: unsupported role")
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
                raise ValueError(f"{path}:{line_no}: message content must be non-empty text")
            fingerprint = hashlib.sha256(
                json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if fingerprint in fingerprints:
                raise ValueError(f"{path}:{line_no}: duplicate conversation")
            fingerprints.add(fingerprint)
            records.append(item)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/programming_ru_100.jsonl")
    parser.add_argument("--output-dir", default="data/splits")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.05 <= args.validation_ratio <= 0.3:
        parser.error("--validation-ratio must be between 0.05 and 0.30")

    records = load_records(Path(args.input))
    if len(records) < 10:
        raise SystemExit("At least 10 conversations are required for a useful split.")
    random.Random(args.seed).shuffle(records)
    validation_count = max(1, round(len(records) * args.validation_ratio))
    validation = records[:validation_count]
    train = records[validation_count:]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train", train), ("validation", validation)):
        target = out / f"{name}.jsonl"
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for record in subset:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "source": str(Path(args.input)),
        "total": len(records),
        "train": len(train),
        "validation": len(validation),
        "validation_ratio": args.validation_ratio,
        "seed": args.seed,
        "warning": "Keep the validation split out of training and do not tune repeatedly on a final test set."
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"OK: total={len(records)} train={len(train)} validation={len(validation)}")
    print(f"Splits written to {out}")


if __name__ == "__main__":
    main()
