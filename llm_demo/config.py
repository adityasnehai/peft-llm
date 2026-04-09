from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .paths import STYLE_DATASET_PATH


AdapterType = Literal["auto", "lora", "qlora"]
ResolvedAdapterType = Literal["lora", "qlora"]
DeviceType = Literal["auto", "cpu", "cuda"]

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_PROMPT = (
    "You are a professional writing assistant.\n"
    "Rewrite the source text so it sounds polished, concise, and professional.\n"
    "Keep the meaning intact and do not add explanations."
)
DEFAULT_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    adapter_type: ResolvedAdapterType
    base_model_name: str = DEFAULT_BASE_MODEL
    dataset_path: Path = STYLE_DATASET_PATH
    prompt_text: str = DEFAULT_PROMPT
    train_split: float = 0.8
    val_split: float = 0.1
    max_train_examples: int = 24
    max_eval_examples: int = 8
    max_sequence_length: int = 192
    max_new_tokens: int = 72
    train_batch_size: int = 2
    eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    epochs: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES
    seed: int = 7
    eval_samples_to_log: int = 6
    log_every: int = 1
    save_best_only: bool = False
    extra_options: dict[str, str] = field(default_factory=dict)


def build_config(
    *,
    adapter_type: ResolvedAdapterType,
    device_type: str,
    run_name: str,
    base_model_name: str = DEFAULT_BASE_MODEL,
    dataset_path: Path = STYLE_DATASET_PATH,
) -> RunConfig:
    if device_type == "cpu":
        return RunConfig(
            run_name=run_name,
            adapter_type=adapter_type,
            base_model_name=base_model_name,
            dataset_path=dataset_path,
            max_train_examples=20,
            max_eval_examples=6,
            max_sequence_length=160,
            max_new_tokens=48,
            train_batch_size=1,
            eval_batch_size=1,
            gradient_accumulation_steps=1,
            epochs=2,
            learning_rate=1.5e-4,
            eval_samples_to_log=4,
        )

    if adapter_type == "qlora":
        return RunConfig(
            run_name=run_name,
            adapter_type=adapter_type,
            base_model_name=base_model_name,
            dataset_path=dataset_path,
            max_train_examples=24,
            max_eval_examples=8,
            max_sequence_length=192,
            max_new_tokens=64,
            train_batch_size=2,
            eval_batch_size=1,
            gradient_accumulation_steps=8,
            epochs=4,
            learning_rate=2e-4,
            eval_samples_to_log=6,
        )

    return RunConfig(
        run_name=run_name,
        adapter_type=adapter_type,
        base_model_name=base_model_name,
        dataset_path=dataset_path,
        max_train_examples=24,
        max_eval_examples=8,
        max_sequence_length=192,
        max_new_tokens=64,
        train_batch_size=2,
        eval_batch_size=1,
        gradient_accumulation_steps=4,
        epochs=4,
        learning_rate=1e-4,
        eval_samples_to_log=6,
    )
