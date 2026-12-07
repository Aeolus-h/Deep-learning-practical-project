"""Dataset loading, deterministic splitting, and character vocabulary helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "faq.json"


def load_faqs(path: Path = DATA_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        faqs = json.load(file)
    if not isinstance(faqs, list) or not faqs:
        raise ValueError(f"FAQ dataset must be a non-empty JSON list: {path}")

    labels: set[str] = set()
    for faq in faqs:
        if not all(key in faq for key in ("intent", "question", "answer", "examples")):
            raise ValueError(f"FAQ item is missing required fields: {faq}")
        if faq["intent"] in labels:
            raise ValueError(f"Duplicate FAQ intent: {faq['intent']}")
        if not faq["examples"]:
            raise ValueError(f"FAQ intent has no examples: {faq['intent']}")
        labels.add(faq["intent"])
    return faqs


def make_examples(faqs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (question.strip(), faq["intent"])
        for faq in faqs
        for question in faq["examples"]
        if question.strip()
    ]


def split_examples(
    examples: list[tuple[str, str]], seed: int = 42
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Split each intent independently: 70% train, 10% validation, 20% test."""
    grouped: dict[str, list[tuple[str, str]]] = {}
    for example in examples:
        grouped.setdefault(example[1], []).append(example)

    rng = random.Random(seed)
    train: list[tuple[str, str]] = []
    validation: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []
    for label in sorted(grouped):
        items = grouped[label][:]
        rng.shuffle(items)
        if len(items) < 3:
            raise ValueError(f"Intent {label!r} needs at least 3 examples to split")
        n_test = max(1, round(len(items) * 0.2))
        n_validation = max(1, round(len(items) * 0.1))
        while n_test + n_validation >= len(items):
            n_test -= 1
        test.extend(items[:n_test])
        validation.extend(items[n_test : n_test + n_validation])
        train.extend(items[n_test + n_validation :])

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    return train, validation, test


def build_vocabulary(
    examples: list[tuple[str, str]], max_size: int = 5000
) -> dict[str, int]:
    chars = sorted({char for question, _ in examples for char in question})
    return {"<pad>": 0, "<unk>": 1, **{
        char: index + 2 for index, char in enumerate(chars[: max_size - 2])
    }}


def encode_question(
    question: str, vocabulary: dict[str, int], max_length: int = 64
) -> list[int]:
    ids = [vocabulary.get(char, vocabulary["<unk>"]) for char in question.strip()]
    ids = ids[:max_length]
    return ids + [vocabulary["<pad>"]] * (max_length - len(ids))
