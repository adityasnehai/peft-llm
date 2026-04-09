from __future__ import annotations

import argparse
import importlib.util
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .analysis import (
    fit_diagnosis,
    save_adapter_checkpoint,
    save_epoch_metrics,
    save_final_samples,
    save_plots,
    save_prediction_rows,
    save_run_summary,
)
from .config import RunConfig, build_config
from .data import (
    RewriteDataset,
    build_collator,
    build_dataloaders,
    ensure_directories,
    limit_examples,
    load_style_examples,
    split_examples,
    write_default_dataset,
)
from .metrics import safe_perplexity
from .model import load_model_bundle
from .reporting import print_run_footer, print_run_header
from .system import resolve_device, set_seed
from .training import evaluate_model, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a small LLM with PEFT, LoRA, or QLoRA for style transfer.")
    parser.add_argument("--adapter", choices=["auto", "lora", "qlora"], default="auto")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset-path", default=str(Path("data") / "style_transfer_rewrites.csv"))
    parser.add_argument("--run-name", default="style_transfer")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--train-batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-sequence-length", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-eval-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def _resolve_adapter(adapter_arg: str, device: torch.device) -> str:
    if adapter_arg != "auto":
        return adapter_arg
    if device.type != "cuda":
        return "lora"
    return "qlora" if importlib.util.find_spec("bitsandbytes") is not None else "lora"


def _apply_overrides(config: RunConfig, args: argparse.Namespace) -> RunConfig:
    overrides = {}
    for field_name, arg_name in (
        ("epochs", "epochs"),
        ("train_batch_size", "train_batch_size"),
        ("eval_batch_size", "eval_batch_size"),
        ("gradient_accumulation_steps", "gradient_accumulation_steps"),
        ("learning_rate", "learning_rate"),
        ("max_sequence_length", "max_sequence_length"),
        ("max_new_tokens", "max_new_tokens"),
        ("max_train_examples", "max_train_examples"),
        ("max_eval_examples", "max_eval_examples"),
        ("seed", "seed"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            overrides[field_name] = value
    if overrides:
        config = replace(config, **overrides)
    return config


def _build_test_loader(examples, tokenizer, config: RunConfig) -> DataLoader:
    dataset = RewriteDataset(examples, tokenizer, config.prompt_text, config.max_sequence_length)
    return DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=build_collator(tokenizer, config.max_sequence_length),
    )


def main() -> None:
    args = parse_args()
    requested_device = resolve_device(args.device)
    adapter_type = _resolve_adapter(args.adapter, requested_device)

    config = build_config(
        adapter_type=adapter_type,
        device_type=requested_device.type,
        run_name=args.run_name,
        base_model_name=args.base_model,
        dataset_path=Path(args.dataset_path),
    )
    config = _apply_overrides(config, args)

    ensure_directories()
    write_default_dataset(config.dataset_path)
    set_seed(config.seed)

    examples = load_style_examples(config.dataset_path)
    split_map = split_examples(examples, config.train_split, config.val_split, config.seed)
    train_examples = limit_examples(split_map["train"], config.max_train_examples)
    val_examples = limit_examples(split_map["val"], config.max_eval_examples)
    test_examples = split_map["test"] or val_examples

    if not train_examples or not val_examples:
        raise ValueError("The dataset must contain at least one train example and one validation example.")

    model_bundle = load_model_bundle(config, requested_device)
    train_loader, val_loader = build_dataloaders(train_examples, val_examples, model_bundle.tokenizer, config)
    test_loader = _build_test_loader(test_examples, model_bundle.tokenizer, config)

    print_run_header(
        config=config,
        dataset_source=str(config.dataset_path),
        train_examples=len(train_examples),
        val_examples=len(val_examples),
        test_examples=len(test_examples),
        device=requested_device,
        model=model_bundle.model,
        precision=model_bundle.precision,
        target_modules=model_bundle.target_modules,
    )

    start_time = time.perf_counter()
    epoch_metrics, _best_predictions, train_summary = train_model(
        model_bundle.model,
        model_bundle.tokenizer,
        train_loader,
        val_loader,
        config,
        requested_device,
    )
    total_runtime = time.perf_counter() - start_time

    final_test_result = evaluate_model(model_bundle.model, model_bundle.tokenizer, test_loader, config, requested_device)

    metrics_path = save_epoch_metrics(epoch_metrics, config.run_name)
    predictions_path = save_prediction_rows(final_test_result.predictions, config.run_name)
    samples_path = save_final_samples(final_test_result.predictions, config.run_name)
    plot_paths = save_plots(epoch_metrics, config.run_name)
    checkpoint_path = save_adapter_checkpoint(model_bundle.model, model_bundle.tokenizer, config.run_name)
    diagnosis = fit_diagnosis(epoch_metrics)
    summary = {
        "run_name": config.run_name,
        "adapter_type": config.adapter_type,
        "base_model_name": config.base_model_name,
        "dataset_path": str(config.dataset_path),
        "device": str(requested_device),
        "precision": model_bundle.precision,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "test_examples": len(test_examples),
        "epochs": config.epochs,
        "train_batch_size": config.train_batch_size,
        "eval_batch_size": config.eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "max_sequence_length": config.max_sequence_length,
        "max_new_tokens": config.max_new_tokens,
        "target_modules": list(model_bundle.target_modules),
        "total_parameters": model_bundle.total_parameters,
        "trainable_parameters": model_bundle.trainable_parameters,
        "epoch_metrics": epoch_metrics,
        "best_validation_summary": train_summary,
        "final_test_metrics": {
            "loss": final_test_result.loss,
            "perplexity": safe_perplexity(final_test_result.loss),
            "exact_match": final_test_result.exact_match,
            "rouge_l": final_test_result.rouge_l,
            "token_f1": final_test_result.token_f1,
            "sequence_similarity": final_test_result.sequence_similarity,
            "length_ratio": final_test_result.length_ratio,
            "samples_per_second": final_test_result.samples_per_second,
            "eval_seconds": final_test_result.eval_seconds,
        },
        "diagnosis": diagnosis,
        "metrics_csv": str(metrics_path),
        "predictions_csv": str(predictions_path),
        "sample_text": str(samples_path),
        "plot_paths": [str(path) for path in plot_paths],
        "checkpoint_path": str(checkpoint_path),
        "elapsed_seconds": round(total_runtime, 2),
    }
    summary_path = save_run_summary(summary, config.run_name)
    print_run_footer(metrics_path, predictions_path, summary_path, checkpoint_path, diagnosis, total_runtime)


if __name__ == "__main__":
    main()
