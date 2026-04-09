from __future__ import annotations

from pathlib import Path

import torch

from .config import RunConfig
from .data import preview_text
from .model import count_parameters
from .paths import CHECKPOINTS_DIR, METRICS_DIR, PLOTS_DIR, ROOT, SAMPLES_DIR
from .system import format_gib, get_system_ram_bytes


def format_millions(count: int) -> str:
    return f"{count / 1_000_000:.3f}M"


def print_run_header(
    config: RunConfig,
    dataset_source: str,
    train_examples: int,
    val_examples: int,
    test_examples: int,
    device: torch.device,
    model,
    precision: str,
    target_modules: tuple[str, ...],
) -> None:
    print("=" * 78)
    print("PEFT Style-Transfer Lab")
    print("=" * 78)
    print(f"Run name: {config.run_name}")
    print(f"Adapter: {config.adapter_type}")
    print(f"Base model: {config.base_model_name}")
    print(f"Dataset source: {dataset_source}")
    print(f"Prompt: {preview_text(config.prompt_text)}")
    print(f"Train/val/test examples: {train_examples}/{val_examples}/{test_examples}")
    print(f"Device: {device}")
    print(f"Precision: {precision}")
    print(f"System RAM: {format_gib(get_system_ram_bytes())}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"GPU VRAM: {format_gib(torch.cuda.get_device_properties(0).total_memory)}")
    parameter_count = count_parameters(model)
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    trainable_share = (trainable_count / parameter_count * 100.0) if parameter_count else 0.0
    print(f"Model parameters: {parameter_count:,} ({format_millions(parameter_count)})")
    print(f"Trainable parameters: {trainable_count:,} ({trainable_share:.4f}%)")
    print(f"LoRA target modules: {', '.join(target_modules)}")
    print(
        "Training: "
        f"epochs={config.epochs}, batch_size={config.train_batch_size}, "
        f"grad_accum={config.gradient_accumulation_steps}, lr={config.learning_rate}, "
        f"max_seq_len={config.max_sequence_length}"
    )
    print("Artifacts:")
    print(f"  plots -> {PLOTS_DIR.relative_to(ROOT)}")
    print(f"  metrics -> {METRICS_DIR.relative_to(ROOT)}")
    print(f"  samples -> {SAMPLES_DIR.relative_to(ROOT)}")
    print(f"  checkpoints -> {CHECKPOINTS_DIR.relative_to(ROOT)}")
    print("-" * 78)


def print_run_footer(
    metrics_path: Path,
    predictions_path: Path,
    summary_path: Path,
    checkpoint_path: Path,
    diagnosis: str,
    elapsed_seconds: float,
) -> None:
    print("-" * 78)
    print(f"Saved metrics: {metrics_path.relative_to(ROOT)}")
    print(f"Saved predictions: {predictions_path.relative_to(ROOT)}")
    print(f"Saved summary: {summary_path.relative_to(ROOT)}")
    print(f"Saved adapter: {checkpoint_path.relative_to(ROOT)}")
    print(f"Runtime: {elapsed_seconds:.2f} seconds")
    print(f"Diagnosis: {diagnosis}")
