"""Loading and sampling ChartQA examples."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

from PIL import Image


@dataclass(frozen=True)
class ChartQAExample:
    """One question, chart image, and reference answer from ChartQA."""

    id: str
    image: Image.Image
    question: str
    answer: str


def examples_from_records(records: Iterable[dict], split: str) -> list[ChartQAExample]:
    """Convert Hub records into examples with stable split-local identifiers."""
    return [
        ChartQAExample(f"{split}-{index}", record["image"], record["query"], record["label"][0])
        for index, record in enumerate(records)
    ]


def sample(examples: list[ChartQAExample], n: int | None, seed: int) -> list[ChartQAExample]:
    """Return a deterministic random subset, or all examples when n is None."""
    if n is None or n >= len(examples):
        return list(examples)
    if n < 0:
        raise ValueError("n must be non-negative or None")
    return random.Random(seed).sample(examples, n)


def load_chartqa(split: str = "test") -> list[ChartQAExample]:
    """Load a ChartQA split from the Hugging Face Hub."""
    from datasets import load_dataset

    records = load_dataset("HuggingFaceM4/ChartQA", split=split)
    return examples_from_records(records, split)
