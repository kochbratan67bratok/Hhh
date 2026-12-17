# Four-stage fine-tuning

This workflow first asks the existing CodePilot adapter to produce a real, user-facing programming answer in four sections, validates the headings, and only then continues LoRA training into a **new** output directory.

The four sections are concise explanations, not hidden chain-of-thought:
1. Analysis of requirements and constraints.
2. Concrete implementation plan.
3. Correctness checks and edge cases (never claim tests ran unless they did).
4. Complete final solution.

## Colab workflow

Run from the repository root after mounting Google Drive and cloning/pulling this repository:

```bash
%cd /content/Hhh
pip install -r training/requirements.txt
```

### 1. Generate improved targets

Make sure the original adapter exists at `/content/drive/MyDrive/CodePilot/codepilot-qwen-lora`.

```bash
!python training/generate_four_stage.py
```

Inspect `data/four_stage_all.jsonl` and `data/four_stage_rejected.jsonl`. Generation can produce incorrect code; manually review the examples before training. The script rejects answers missing any required section. Do not treat structural validation as proof of code correctness.

### 2. Split the accepted examples

Use a deterministic split after generation:

```python
import json, random
from pathlib import Path
p = Path("/content/Hhh/data")
rows = [json.loads(x) for x in (p / "four_stage_all.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
random.Random(42).shuffle(rows)
cut = max(1, int(len(rows) * 0.9))
for name, part in [("train", rows[:cut]), ("validation", rows[cut:])]:
    (p / f"four_stage_{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in part), encoding="utf-8")
print("train:", cut, "validation:", len(rows) - cut)
```

### 3. Continue training into a separate adapter

Only after reviewing generated answers and confirming both splits contain four sections:

```bash
!python training/continue_lora.py
```

Defaults: 2 epochs, learning rate 5e-5, batch size 1, gradient accumulation 8, max length 1024. The script loads the existing adapter as trainable and writes to `/content/drive/MyDrive/CodePilot/codepilot-qwen-4stage-lora`. It refuses to overwrite a non-empty output folder. The original `codepilot-qwen-lora` remains untouched.

With only around 100 examples, this is a small second-stage fine-tune; compare validation loss and test prompts against the old adapter before choosing which adapter to use.
