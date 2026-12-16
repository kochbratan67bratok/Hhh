#!/usr/bin/env python3
"""Generate answers for a small held-out prompt set; this is not an automatic code benchmark."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter directory.")
    parser.add_argument("--prompts", default="evaluation/smoke_prompts.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=False,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    with Path(args.prompts).open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            item = json.loads(raw)
            messages = [{"role": "user", "content": item["prompt"]}]
            tokens = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)
            with torch.inference_mode():
                output = model.generate(
                    tokens,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            answer = tokenizer.decode(output[0][tokens.shape[-1]:], skip_special_tokens=True)
            print(f"\n## {line_no}. {item.get('category', 'general')}\n{item['prompt']}\n\n{answer}\n")


if __name__ == "__main__":
    main()
