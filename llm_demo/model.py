from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import RunConfig


@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module
    tokenizer: AutoTokenizer
    total_parameters: int
    trainable_parameters: int
    target_modules: tuple[str, ...]
    precision: str


def _resolve_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def discover_target_modules(model: torch.nn.Module, candidates: Iterable[str]) -> tuple[str, ...]:
    available = {module_name.split(".")[-1] for module_name, module in model.named_modules() if hasattr(module, "weight")}
    target_modules = tuple(name for name in candidates if name in available)
    if target_modules:
        return target_modules
    raise ValueError(
        "None of the configured LoRA target modules were found in the model. "
        "Try a different base model or update the target module list."
    )


def _load_quantization_config(device: torch.device):
    if device.type != "cuda":
        raise RuntimeError("QLoRA requires CUDA.")
    import importlib.util

    if importlib.util.find_spec("bitsandbytes") is None:
        raise RuntimeError(
            "bitsandbytes is required for QLoRA but is not installed. "
            "Install requirements-gpu.txt on a CUDA-enabled system."
        )
    try:
        from transformers import BitsAndBytesConfig
    except Exception as exc:  # pragma: no cover - import guard
        raise RuntimeError(
            "Transformers could not import BitsAndBytesConfig for QLoRA."
        ) from exc

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=_resolve_dtype(device),
    )


def load_tokenizer(base_model_name: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model_bundle(config: RunConfig, device: torch.device) -> ModelBundle:
    tokenizer = load_tokenizer(config.base_model_name)
    dtype = _resolve_dtype(device)

    model_kwargs = {
        "trust_remote_code": True,
        "dtype": dtype,
    }

    if config.adapter_type == "qlora":
        quantization_config = _load_quantization_config(device)
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["device_map"] = None

    model = AutoModelForCausalLM.from_pretrained(config.base_model_name, **model_kwargs)
    model.config.use_cache = False

    if config.adapter_type == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.to(device)

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    target_modules = discover_target_modules(model, config.lora_target_modules)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        target_modules=list(target_modules),
    )
    model = get_peft_model(model, lora_config)

    total_parameters = count_parameters(model)
    trainable_parameters = count_trainable_parameters(model)
    precision = "4-bit nf4" if config.adapter_type == "qlora" else ("bf16" if dtype == torch.bfloat16 else "fp16/fp32")
    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        total_parameters=total_parameters,
        trainable_parameters=trainable_parameters,
        target_modules=target_modules,
        precision=precision,
    )
