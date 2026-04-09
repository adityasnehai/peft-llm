# PEFT Style-Transfer Lab

A compact, GitHub-ready mini project for fine-tuning a small open LLM with PEFT, LoRA, and QLoRA on a style-transfer / rewrite task.

The goal is to turn casual text into polished professional writing while printing the metrics and artifacts you need for interview discussion:

- train loss
- eval loss
- perplexity
- exact match
- ROUGE-L
- token F1
- sequence similarity
- length ratio
- training and evaluation time
- peak GPU memory
- trainable parameter count

## Why this project works well

- It is small enough to run on a consumer GPU.
- It demonstrates real PEFT concepts instead of from-scratch toy training.
- It gives you clean before/after samples for interviews.
- It is modular, reproducible, and easy to compare across `lora` and `qlora` runs.

## Layout

```text
peft-style-transfer-lab/
  llm_demo/
    analysis.py
    cli.py
    config.py
    data.py
    metrics.py
    model.py
    reporting.py
    system.py
    training.py
  data/
    style_transfer_rewrites.csv
  artifacts/
    checkpoints/
    metrics/
    plots/
    samples/
  style_transfer_demo.py
  pyproject.toml
  requirements.txt
  requirements-gpu.txt
  setup.ps1
```

## Setup

```powershell
cd "a:\AI Projects\peft-style-transfer-lab"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For true QLoRA on a CUDA machine, install the optional GPU dependency as well:

```powershell
pip install -r requirements-gpu.txt
```

If you want to keep packages local to the repo, you can still use:

```powershell
python -m pip install --no-user --target ".python_packages" -r requirements.txt
```

## Run

The main entrypoint is:

```powershell
python style_transfer_demo.py --adapter auto
```

Useful variants:

```powershell
python style_transfer_demo.py --adapter lora
python style_transfer_demo.py --adapter qlora
python style_transfer_demo.py --device cpu
python style_transfer_demo.py --run-name lora_baseline
```

Recommended default behavior:

- `--adapter auto` chooses `qlora` on CUDA if `bitsandbytes` is installed, otherwise `lora`
- `--device cpu` gives you a lightweight sanity-check run
- `--base-model Qwen/Qwen2.5-0.5B-Instruct` is the default small model

If that base model is not available in your environment, switch to another small causal LM that supports LoRA-style fine-tuning.

## Dataset

The included sample dataset is `data/style_transfer_rewrites.csv`.

Schema:

- `split`: `train`, `val`, or `test`
- `style_label`: task label
- `source_text`: informal input
- `target_text`: professional rewrite

You can replace the CSV with your own paired rewrite data as long as the column names stay the same.

## Outputs

Run artifacts are written to:

- `artifacts/metrics/`
- `artifacts/plots/`
- `artifacts/samples/`
- `artifacts/checkpoints/`

Each run saves:

- epoch-level metrics CSV
- final predictions CSV
- summary JSON
- learning-curve plots
- human-readable sample text
- PEFT adapter checkpoint

## Metrics to talk about in interviews

Use these as your story:

1. QLoRA or LoRA reduced the number of trainable parameters dramatically.
2. Loss fell across epochs while ROUGE-L and token F1 improved on held-out data.
3. The model learned a more professional tone, not just memorized examples.
4. Peak GPU memory stayed manageable compared with full fine-tuning.
5. The failure cases still show where the adapter struggled or overfit.

## Suggested interview narrative

- "I built a PEFT pipeline for rewriting informal text into polished professional language."
- "I compared LoRA and QLoRA on the same dataset and logged quantitative as well as qualitative metrics."
- "I saved adapter checkpoints, sample generations, and evaluation plots so the results were reproducible."
- "I analyzed overfitting through the gap between training loss and held-out rewrite quality."

## Tips

- Start with `--device cpu` if you just want to validate the pipeline.
- Use `--adapter lora` if your system does not support bitsandbytes cleanly.
- Use a small batch size and short sequence length if you are VRAM-limited.
- Keep the dataset narrow so the rewrite improvement is easy to see.
