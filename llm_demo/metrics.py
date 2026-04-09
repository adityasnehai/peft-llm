from __future__ import annotations

import math
import re
from difflib import SequenceMatcher
from statistics import mean
from typing import Iterable


_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower())).strip()


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(normalize_text(text))


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = tokenize_words(prediction)
    ref_tokens = tokenize_words(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    ref_counts: dict[str, int] = {}
    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1

    overlap = sum(min(pred_counts.get(token, 0), ref_counts.get(token, 0)) for token in set(pred_counts) | set(ref_counts))
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(left: list[str], right: list[str]) -> int:
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token_left in left:
        current = [0]
        for index, token_right in enumerate(right, start=1):
            if token_left == token_right:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    pred_tokens = tokenize_words(prediction)
    ref_tokens = tokenize_words(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision == 0.0 or recall == 0.0:
        return 0.0
    beta = 1.2
    beta_sq = beta * beta
    return ((1 + beta_sq) * precision * recall) / (recall + beta_sq * precision)


def length_ratio(prediction: str, reference: str) -> float:
    reference_tokens = tokenize_words(reference)
    if not reference_tokens:
        return 0.0
    return len(tokenize_words(prediction)) / len(reference_tokens)


def sequence_similarity(prediction: str, reference: str) -> float:
    return SequenceMatcher(None, normalize_text(prediction), normalize_text(reference)).ratio()


def average(values: Iterable[float]) -> float:
    values_list = list(values)
    return mean(values_list) if values_list else 0.0


def safe_perplexity(loss_value: float) -> float:
    return math.exp(min(loss_value, 20.0))
