from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup

from .analysis import save_epoch_sample_text
from .config import RunConfig
from .metrics import average, exact_match, length_ratio, rouge_l, safe_perplexity, sequence_similarity, token_f1


@dataclass(frozen=True)
class EvaluationResult:
    loss: float
    exact_match: float
    rouge_l: float
    token_f1: float
    sequence_similarity: float
    length_ratio: float
    samples_per_second: float
    predictions: list[dict[str, str]]
    eval_seconds: float


def _move_batch_to_device(batch: dict[str, torch.Tensor | list[str]], device: torch.device) -> dict[str, torch.Tensor | list[str]]:
    moved: dict[str, torch.Tensor | list[str]] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _trim_text(text: str) -> str:
    cleaned = text.strip()
    for marker in ("### Instruction", "### Source", "### Rewrite", "###"):
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[0].strip()
    return cleaned.strip()


@torch.no_grad()
def evaluate_model(
    model,
    tokenizer,
    eval_loader,
    config: RunConfig,
    device: torch.device,
) -> EvaluationResult:
    model.eval()
    loss_values: list[float] = []
    exact_match_values: list[float] = []
    rouge_values: list[float] = []
    token_f1_values: list[float] = []
    similarity_values: list[float] = []
    length_ratios: list[float] = []
    prediction_rows: list[dict[str, str]] = []

    started = time.perf_counter()
    for batch_index, batch in enumerate(eval_loader):
        moved_batch = _move_batch_to_device(batch, device)
        outputs = model(
            input_ids=moved_batch["input_ids"],
            attention_mask=moved_batch["attention_mask"],
            labels=moved_batch["labels"],
        )
        loss_values.append(float(outputs.loss.item()))

        source_texts = batch["source_texts"]
        target_texts = batch["target_texts"]
        prompts = batch["prompts"]

        for row_index, prompt_text in enumerate(prompts):
            prompt_inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
            generated = model.generate(
                **prompt_inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            generated_text = tokenizer.decode(
                generated[0][prompt_inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            prediction = _trim_text(generated_text)
            reference = target_texts[row_index]

            em = exact_match(prediction, reference)
            rouge = rouge_l(prediction, reference)
            f1 = token_f1(prediction, reference)
            sim = sequence_similarity(prediction, reference)
            ratio = length_ratio(prediction, reference)

            exact_match_values.append(em)
            rouge_values.append(rouge)
            token_f1_values.append(f1)
            similarity_values.append(sim)
            length_ratios.append(ratio)
            prediction_rows.append(
                {
                    "source_text": source_texts[row_index],
                    "reference_text": reference,
                    "prediction_text": prediction,
                    "exact_match": f"{em:.6f}",
                    "rouge_l": f"{rouge:.6f}",
                    "token_f1": f"{f1:.6f}",
                    "sequence_similarity": f"{sim:.6f}",
                    "length_ratio": f"{ratio:.6f}",
                }
            )

    eval_seconds = time.perf_counter() - started
    samples_per_second = (len(prediction_rows) / eval_seconds) if eval_seconds > 0 else 0.0
    return EvaluationResult(
        loss=average(loss_values),
        exact_match=average(exact_match_values),
        rouge_l=average(rouge_values),
        token_f1=average(token_f1_values),
        sequence_similarity=average(similarity_values),
        length_ratio=average(length_ratios),
        samples_per_second=samples_per_second,
        predictions=prediction_rows,
        eval_seconds=eval_seconds,
    )


def train_model(
    model,
    tokenizer,
    train_loader,
    eval_loader,
    config: RunConfig,
    device: torch.device,
) -> tuple[list[dict[str, float]], list[dict[str, str]], dict[str, float]]:
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps_per_epoch = max(1, (len(train_loader) + config.gradient_accumulation_steps - 1) // config.gradient_accumulation_steps)
    total_steps = max(1, steps_per_epoch * config.epochs)
    warmup_steps = max(1, int(total_steps * config.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    epoch_metrics: list[dict[str, float]] = []
    best_predictions: list[dict[str, str]] = []
    best_eval_loss = float("inf")
    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    for epoch in range(1, config.epochs + 1):
        model.train()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        running_losses: list[float] = []

        for step, batch in enumerate(train_loader, start=1):
            moved_batch = _move_batch_to_device(batch, device)
            outputs = model(
                input_ids=moved_batch["input_ids"],
                attention_mask=moved_batch["attention_mask"],
                labels=moved_batch["labels"],
            )
            loss = outputs.loss / config.gradient_accumulation_steps
            loss.backward()
            running_losses.append(float(outputs.loss.item()))

            if step % config.gradient_accumulation_steps == 0 or step == len(train_loader):
                clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_seconds = time.perf_counter() - started
        train_loss = average(running_losses)
        evaluation = evaluate_model(model, tokenizer, eval_loader, config, device)
        train_samples_per_second = (len(train_loader.dataset) / train_seconds) if train_seconds > 0 else 0.0

        if evaluation.loss < best_eval_loss:
            best_eval_loss = evaluation.loss
            best_predictions = evaluation.predictions

        peak_memory_gb = 0.0
        if torch.cuda.is_available():
            peak_memory_gb = torch.cuda.max_memory_allocated() / (1024**3)

        epoch_row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "eval_loss": evaluation.loss,
            "perplexity": safe_perplexity(evaluation.loss),
            "exact_match": evaluation.exact_match,
            "rouge_l": evaluation.rouge_l,
            "token_f1": evaluation.token_f1,
            "sequence_similarity": evaluation.sequence_similarity,
            "length_ratio": evaluation.length_ratio,
            "train_seconds": train_seconds,
            "train_samples_per_second": train_samples_per_second,
            "eval_seconds": evaluation.eval_seconds,
            "eval_samples_per_second": evaluation.samples_per_second,
            "peak_memory_gb": peak_memory_gb,
            "trainable_parameters": float(trainable_params),
            "effective_batch_size": float(config.train_batch_size * config.gradient_accumulation_steps),
        }
        epoch_metrics.append(epoch_row)

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"eval_loss={evaluation.loss:.4f} | "
            f"rougeL={evaluation.rouge_l:.3f} | "
            f"exact_match={evaluation.exact_match:.3f} | "
            f"token_f1={evaluation.token_f1:.3f}"
        )
        if epoch % config.log_every == 0:
            save_epoch_sample_text(epoch, evaluation.predictions, config)

    summary = {
        "best_eval_loss": best_eval_loss,
        "final_eval_loss": epoch_metrics[-1]["eval_loss"],
        "final_rouge_l": epoch_metrics[-1]["rouge_l"],
        "final_exact_match": epoch_metrics[-1]["exact_match"],
        "final_token_f1": epoch_metrics[-1]["token_f1"],
        "final_length_ratio": epoch_metrics[-1]["length_ratio"],
        "trainable_parameters": float(trainable_params),
    }
    return epoch_metrics, best_predictions, summary
