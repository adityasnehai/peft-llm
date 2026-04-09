from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

from .config import RunConfig
from .paths import CHECKPOINTS_DIR, DATA_DIR, METRICS_DIR, MPLCONFIG_DIR, PLOTS_DIR, SAMPLES_DIR, STYLE_DATASET_PATH


DEFAULT_STYLE_DATASET = [
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "hey can you send me the updated slides asap",
        "target_text": "Could you please send me the updated slides as soon as possible?",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "this report is kinda messy and needs fixing",
        "target_text": "This report needs revision.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "i think we should maybe meet tomorrow if that works",
        "target_text": "I think we should meet tomorrow if that works for you.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "sorry i was late the traffic was bad",
        "target_text": "Apologies for my delay; the traffic was heavy.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "can u share the budget numbers with the team",
        "target_text": "Could you share the budget numbers with the team?",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "we need to fix this bug right now its breaking everything",
        "target_text": "We need to fix this bug immediately because it is breaking the workflow.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "that idea is pretty solid tbh",
        "target_text": "That idea is quite solid.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "the api response looks weird and maybe the schema is off",
        "target_text": "The API response appears unusual, and the schema may be incorrect.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "i dont have bandwidth for this today",
        "target_text": "I do not have the bandwidth to address this today.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "lets keep the meeting short and focused",
        "target_text": "Let us keep the meeting concise and focused.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "the docs are kinda hard to follow",
        "target_text": "The documentation is difficult to follow.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "we should probably wait until qa gives the go ahead",
        "target_text": "We should wait until QA gives approval.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "can you ping me when the build is done",
        "target_text": "Please notify me when the build is complete.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "this change might break prod if we are not careful",
        "target_text": "This change may affect production if we are not careful.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "i'm not sure this is the best approach",
        "target_text": "I am not certain this is the best approach.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "we gotta clean up the email draft before sending it",
        "target_text": "We need to clean up the email draft before sending it.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "the customer sounded upset on the call",
        "target_text": "The customer sounded dissatisfied during the call.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "please dont forget the notes from yesterday",
        "target_text": "Please do not forget the notes from yesterday.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "the workaround is messy but it gets the job done",
        "target_text": "The workaround is not ideal, but it resolves the issue.",
    },
    {
        "split": "train",
        "style_label": "informal_to_professional",
        "source_text": "that timeline seems a bit too aggressive",
        "target_text": "That timeline seems overly ambitious.",
    },
    {
        "split": "val",
        "style_label": "informal_to_professional",
        "source_text": "yo can we move the deadline back a day",
        "target_text": "Could we move the deadline back by one day?",
    },
    {
        "split": "val",
        "style_label": "informal_to_professional",
        "source_text": "i feel like this draft needs one more pass",
        "target_text": "I think this draft needs one more review.",
    },
    {
        "split": "val",
        "style_label": "informal_to_professional",
        "source_text": "the service keeps crashing after login",
        "target_text": "The service keeps crashing after login.",
    },
    {
        "split": "val",
        "style_label": "informal_to_professional",
        "source_text": "can you send the invoice whenever you get a sec",
        "target_text": "Could you send the invoice when you have a moment?",
    },
    {
        "split": "test",
        "style_label": "informal_to_professional",
        "source_text": "this update is good but the wording sounds casual",
        "target_text": "This update is good, but the wording sounds informal.",
    },
    {
        "split": "test",
        "style_label": "informal_to_professional",
        "source_text": "pls confirm if the room is booked for friday",
        "target_text": "Please confirm whether the room is booked for Friday.",
    },
    {
        "split": "test",
        "style_label": "informal_to_professional",
        "source_text": "we need a cleaner summary for leadership",
        "target_text": "We need a more polished summary for leadership.",
    },
]


@dataclass(frozen=True)
class StyleTransferExample:
    split: str
    style_label: str
    source_text: str
    target_text: str


def ensure_directories() -> None:
    for directory in (PLOTS_DIR, METRICS_DIR, SAMPLES_DIR, CHECKPOINTS_DIR, DATA_DIR, MPLCONFIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def preview_text(text: str, max_chars: int = 220) -> str:
    compact = " ".join(text.split())
    return compact[:max_chars] + ("..." if len(compact) > max_chars else "")


def write_default_dataset(path: Path = STYLE_DATASET_PATH) -> Path:
    ensure_directories()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "style_label", "source_text", "target_text"])
        writer.writeheader()
        writer.writerows(DEFAULT_STYLE_DATASET)
    return path


def load_style_examples(path: Path) -> list[StyleTransferExample]:
    dataset_path = path if path.exists() else write_default_dataset(path)
    examples: list[StyleTransferExample] = []
    with dataset_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            examples.append(
                StyleTransferExample(
                    split=(row.get("split") or "train").strip().lower(),
                    style_label=(row.get("style_label") or "informal_to_professional").strip(),
                    source_text=(row.get("source_text") or "").strip(),
                    target_text=(row.get("target_text") or "").strip(),
                )
            )
    return examples


def split_examples(examples: Sequence[StyleTransferExample], train_split: float, val_split: float, seed: int) -> dict[str, list[StyleTransferExample]]:
    explicit_splits = {"train": [], "val": [], "test": []}
    explicit_names = {example.split for example in examples}
    has_validation_splits = bool(explicit_names & {"val", "test"})
    if has_validation_splits:
        for example in examples:
            split = example.split if example.split in explicit_splits else "train"
            explicit_splits[split].append(example)
        return explicit_splits

    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    train_end = max(1, int(len(shuffled) * train_split))
    val_end = min(len(shuffled), train_end + max(1, int(len(shuffled) * val_split)))
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def limit_examples(examples: Sequence[StyleTransferExample], max_items: int | None) -> list[StyleTransferExample]:
    items = list(examples)
    return items if max_items is None else items[:max_items]


def build_prompt(example: StyleTransferExample, instruction: str) -> str:
    return (
        f"### Instruction\n{instruction}\n\n"
        f"### Source\n{example.source_text}\n\n"
        "### Rewrite\n"
    )


class RewriteDataset(Dataset[dict[str, str]]):
    def __init__(self, examples: Sequence[StyleTransferExample], tokenizer: PreTrainedTokenizerBase, instruction: str, max_length: int) -> None:
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.instruction = instruction
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, str]:
        example = self.examples[index]
        prompt_text = build_prompt(example, self.instruction)
        full_text = f"{prompt_text}{example.target_text}{self.tokenizer.eos_token or ''}"
        return {
            "prompt_text": prompt_text,
            "full_text": full_text,
            "source_text": example.source_text,
            "target_text": example.target_text,
            "style_label": example.style_label,
        }


def build_collator(tokenizer: PreTrainedTokenizerBase, max_length: int):
    def collate(batch: list[dict[str, str]]) -> dict[str, torch.Tensor | list[str]]:
        prompt_texts = [item["prompt_text"] for item in batch]
        full_texts = [item["full_text"] for item in batch]

        prompt_tokens = tokenizer(prompt_texts, add_special_tokens=False, truncation=True, max_length=max_length)
        tokenized = tokenizer(
            full_texts,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )

        labels = tokenized["input_ids"].clone()
        for row_index, prompt_ids in enumerate(prompt_tokens["input_ids"]):
            prompt_len = min(len(prompt_ids), labels.size(1))
            labels[row_index, :prompt_len] = -100
            labels[row_index, tokenized["attention_mask"][row_index] == 0] = -100

        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": labels,
            "source_texts": [item["source_text"] for item in batch],
            "target_texts": [item["target_text"] for item in batch],
            "prompts": prompt_texts,
        }

    return collate


def build_dataloaders(
    train_examples: Sequence[StyleTransferExample],
    val_examples: Sequence[StyleTransferExample],
    tokenizer: PreTrainedTokenizerBase,
    config: RunConfig,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = RewriteDataset(train_examples, tokenizer, config.prompt_text, config.max_sequence_length)
    val_dataset = RewriteDataset(val_examples, tokenizer, config.prompt_text, config.max_sequence_length)
    collate_fn = build_collator(tokenizer, config.max_sequence_length)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader
