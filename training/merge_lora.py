#!/usr/bin/env python3
"""Merge the CodePilot LoRA adapter into a standalone model directory."""

import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser(description="Merge CodePilot LoRA into base model")
    parser.add_argument(
        "--base",
        default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        help="Hugging Face base model ID or local directory",
    )
    parser.add_argument(
        "--adapter",
        default="/content/drive/MyDrive/CodePilot/codepilot-qwen-lora",
        help="Directory containing adapter_config.json and adapter weights",
    )
    parser.add_argument(
        "--output",
        default="/content/CodePilot-v2",
        help="Output directory for the merged standalone model",
    )
    parser.add_argument("--max-shard-size", default="2GB")
    args = parser.parse_args()

    adapter_config = os.path.join(args.adapter, "adapter_config.json")
    if not os.path.isfile(adapter_config):
        raise FileNotFoundError(
            f"LoRA adapter config not found: {adapter_config}. "
            "Mount Google Drive and verify --adapter."
        )

    if os.path.exists(args.output) and os.listdir(args.output):
        raise FileExistsError(
            f"Output directory is not empty: {args.output}. "
            "Choose a new output directory; the script will not overwrite files."
        )

    os.makedirs(args.output, exist_ok=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"Loading base model: {args.base}")
    print(f"Precision: {dtype}")
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    print(f"Loading CodePilot LoRA: {args.adapter}")
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)

    print("Merging LoRA weights into the base model...")
    merged = model.merge_and_unload(safe_merge=True)

    print("Saving standalone model...")
    merged.save_pretrained(
        args.output,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )

    print("Saving tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.save_pretrained(args.output)

    print("\nMerge completed.")
    print(f"Standalone model: {args.output}")
    print("This directory contains merged weights; a separate LoRA adapter is not needed.")
    print("The original base model and adapter directories were not modified.")


if __name__ == "__main__":
    main()
