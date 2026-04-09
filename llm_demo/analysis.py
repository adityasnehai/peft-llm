from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from .config import RunConfig
from .paths import CHECKPOINTS_DIR, METRICS_DIR, PLOTS_DIR, SAMPLES_DIR


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_epoch_metrics(metrics: list[dict[str, float]], run_name: str) -> Path:
    fieldnames = list(metrics[0].keys()) if metrics else []
    output_path = METRICS_DIR / f"metrics_{run_name}.csv"
    return _write_csv(output_path, metrics, fieldnames)


def save_prediction_rows(rows: list[dict[str, str]], run_name: str) -> Path:
    fieldnames = list(rows[0].keys()) if rows else []
    output_path = METRICS_DIR / f"predictions_{run_name}.csv"
    return _write_csv(output_path, rows, fieldnames)


def save_epoch_sample_text(epoch: int, rows: list[dict[str, str]], config: RunConfig) -> Path:
    lines = [
        f"Epoch {epoch} sample predictions",
        "=" * 60,
        f"Run: {config.run_name}",
        "",
    ]
    for row in rows[: config.eval_samples_to_log]:
        lines.extend(
            [
                f"Source: {row['source_text']}",
                f"Reference: {row['reference_text']}",
                f"Prediction: {row['prediction_text']}",
                f"ROUGE-L: {row['rouge_l']} | token_F1: {row['token_f1']}",
                "",
            ]
        )
    path = SAMPLES_DIR / f"epoch_{epoch:02d}_{config.run_name}.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def save_final_samples(rows: list[dict[str, str]], run_name: str) -> Path:
    lines = [
        "Final sample predictions",
        "=" * 60,
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"Source: {row['source_text']}",
                f"Reference: {row['reference_text']}",
                f"Prediction: {row['prediction_text']}",
                "",
            ]
        )
    path = SAMPLES_DIR / f"final_predictions_{run_name}.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _plot_line_chart(epochs: list[float], series: list[tuple[str, list[float]]], title: str, ylabel: str, output_path: Path) -> Path:
    plt.figure(figsize=(9, 5))
    for label, values in series:
        plt.plot(epochs, values, marker="o", label=label)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.25)
    if len(series) > 1:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    return output_path


def save_plots(metrics: list[dict[str, float]], run_name: str) -> list[Path]:
    if not metrics:
        return []

    epochs = [row["epoch"] for row in metrics]
    loss_plot = _plot_line_chart(
        epochs,
        [
            ("train_loss", [row["train_loss"] for row in metrics]),
            ("eval_loss", [row["eval_loss"] for row in metrics]),
            ("perplexity", [row["perplexity"] for row in metrics]),
        ],
        "Training and Evaluation Loss",
        "Value",
        PLOTS_DIR / f"loss_curves_{run_name}.png",
    )
    quality_plot = _plot_line_chart(
        epochs,
        [
            ("exact_match", [row["exact_match"] for row in metrics]),
            ("rouge_l", [row["rouge_l"] for row in metrics]),
            ("token_f1", [row["token_f1"] for row in metrics]),
            ("sequence_similarity", [row["sequence_similarity"] for row in metrics]),
        ],
        "Rewrite Quality Metrics",
        "Score",
        PLOTS_DIR / f"quality_metrics_{run_name}.png",
    )
    efficiency_plot = _plot_line_chart(
        epochs,
        [
            ("train_seconds", [row["train_seconds"] for row in metrics]),
            ("eval_seconds", [row["eval_seconds"] for row in metrics]),
            ("peak_memory_gb", [row["peak_memory_gb"] for row in metrics]),
        ],
        "Training Efficiency",
        "Value",
        PLOTS_DIR / f"efficiency_metrics_{run_name}.png",
    )
    return [loss_plot, quality_plot, efficiency_plot]


def fit_diagnosis(metrics: list[dict[str, float]]) -> str:
    if len(metrics) < 2:
        return "insufficient epochs for diagnosis"

    first, last = metrics[0], metrics[-1]
    train_drop = first["train_loss"] - last["train_loss"]
    eval_drop = first["eval_loss"] - last["eval_loss"]
    gap = last["eval_loss"] - last["train_loss"]

    if train_drop < 0.05 and eval_drop < 0.05:
        return "likely underfitting"
    if gap > 0.25 and eval_drop < train_drop * 0.5:
        return "likely overfitting"
    return "reasonable fit"


def save_run_summary(summary: dict[str, object], run_name: str) -> Path:
    output_path = METRICS_DIR / f"run_summary_{run_name}.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_path


def save_adapter_checkpoint(model, tokenizer, run_name: str) -> Path:
    output_dir = CHECKPOINTS_DIR / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
