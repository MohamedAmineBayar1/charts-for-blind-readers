"""Turn ChartQA records into supervised fine-tuning examples for Qwen3-VL."""

from __future__ import annotations

import io
import logging
import random
from dataclasses import dataclass

from PIL import Image

from chartreader.data import (
    ChartQAExample,
    ChartTableExample,
    load_chartqa,
    load_chartqa_tables,
    sample,
)
from chartreader.models.base import qa_prompt, table_prompt

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SFTExample:
    """One supervised example: chart image, evaluation prompt and target answer.

    Exactly one of `png` (compressed chart bytes, decoded on access) and `image_obj`
    (an already decoded PIL image) is set.
    """

    id: str
    task: str
    png: bytes | None
    image_obj: Image.Image | None
    prompt: str
    target: str

    def __post_init__(self) -> None:
        """Reject examples that do not carry exactly one of `png` and `image_obj`."""
        if (self.png is None) == (self.image_obj is None):
            raise ValueError("SFTExample requires exactly one of png or image_obj")

    @property
    def image(self) -> Image.Image:
        """Decode the chart PNG (a new PIL image on each access) or return `image_obj`."""
        if self.png is None:
            assert self.image_obj is not None
            return self.image_obj
        with Image.open(io.BytesIO(self.png)) as image:
            image.load()
            return image.copy()


def sft_from_tables(examples: list[ChartTableExample]) -> list[SFTExample]:
    """Convert table examples into SFT examples, skipping tables with no data rows."""
    prompt = table_prompt()
    converted: list[SFTExample] = []
    skipped = 0
    for example in examples:
        if not example.table.rows:
            skipped += 1
            continue
        converted.append(
            SFTExample(
                id=f"table:{example.id}",
                task="table",
                png=example.png,
                image_obj=None,
                prompt=prompt,
                target=example.table.to_markdown(),
            )
        )
    _LOGGER.info(
        "table SFT examples: kept %d of %d, skipped %d with no rows",
        len(converted),
        len(examples),
        skipped,
    )
    return converted


def sft_from_qa(examples: list[ChartQAExample]) -> list[SFTExample]:
    """Convert question-answer examples into SFT examples, skipping empty answers."""
    converted: list[SFTExample] = []
    skipped = 0
    for example in examples:
        if not example.answer.strip():
            skipped += 1
            continue
        converted.append(
            SFTExample(
                id=f"qa:{example.id}",
                task="qa",
                # Keep only the compressed bytes when available, never a decoded image.
                png=example.png,
                image_obj=None if example.png is not None else example.image,
                prompt=qa_prompt(example.question),
                target=example.answer,
            )
        )
    _LOGGER.info(
        "qa SFT examples: kept %d of %d, skipped %d with empty answers",
        len(converted),
        len(examples),
        skipped,
    )
    return converted


def build_mixture(split: str, n_table: int, n_qa: int, seed: int) -> list[SFTExample]:
    """Sample each task's source `n` examples (0 = none) and return one seeded shuffle."""
    tables = sft_from_tables(sample(load_chartqa_tables(split), n_table, seed))
    qa = sft_from_qa(sample(load_chartqa(split), n_qa, seed))
    mixture = tables + qa
    random.Random(seed).shuffle(mixture)
    _LOGGER.info(
        "SFT mixture split=%s seed=%d: %d table + %d qa = %d examples",
        split,
        seed,
        len(tables),
        len(qa),
        len(mixture),
    )
    return mixture
