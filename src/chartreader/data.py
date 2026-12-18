"""Loading and sampling ChartQA examples."""

from __future__ import annotations

import io
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

from chartreader.table import Table, table_from_csv

CHARTQA_TABLES_ZIP = "datasets/ahmed-masry/ChartQA/ChartQA Dataset.zip"
_CHARTQA_TABLES_ROOT = "ChartQA Dataset"
_EXTRACTED_MARKER = ".complete"


@dataclass(frozen=True)
class ChartQAExample:
    """One question, chart image, and reference answer from ChartQA."""

    id: str
    image: Image.Image
    question: str
    answer: str


@dataclass(frozen=True)
class ChartTableExample:
    """One chart image and its reference data table from ChartQA.

    The image is kept as compressed PNG bytes and decoded on access, so loading all 1,509
    test charts costs tens of MB instead of gigabytes of decoded pixels.
    """

    id: str
    png: bytes
    table: Table

    @property
    def image(self) -> Image.Image:
        """Decode the chart image (a new PIL image on each access)."""
        with Image.open(io.BytesIO(self.png)) as image:
            image.load()
            return image.copy()


def table_examples_from_files(
    pairs: Iterable[tuple[str, bytes, str]],
) -> list[ChartTableExample]:
    """Build table examples from (file name, PNG bytes, CSV text), sorted by file stem."""
    examples = [
        ChartTableExample(Path(name).stem, png_bytes, table_from_csv(csv_text))
        for name, png_bytes, csv_text in pairs
    ]
    return sorted(examples, key=lambda example: example.id)


def _cache_dir(split: str) -> Path:
    """Return the cache folder for one split's extracted ChartQA files."""
    return Path.home() / ".cache" / "chartreader" / "chartqa-tables" / split


def _extract_tables(split: str, root: Path) -> None:
    """Extract the split's png/ and tables/ folders from the ChartQA zip into `root`."""
    from huggingface_hub import HfFileSystem

    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{_CHARTQA_TABLES_ROOT}/{split}/"
    with HfFileSystem().open(CHARTQA_TABLES_ZIP, "rb") as stream:
        with zipfile.ZipFile(stream) as archive:
            for name in archive.namelist():
                relative = name[len(prefix):]
                if not name.startswith(prefix) or name.endswith("/"):
                    continue
                if not (relative.startswith("png/") or relative.startswith("tables/")):
                    continue
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(name))
    (root / _EXTRACTED_MARKER).write_text("", encoding="utf-8")


def load_chartqa_tables(split: str = "test") -> list[ChartTableExample]:
    """Load a ChartQA split's chart images and reference tables, caching under ~/.cache."""
    root = _cache_dir(split)
    if not (root / _EXTRACTED_MARKER).exists():
        _extract_tables(split, root)
    pairs = []
    for png_path in sorted((root / "png").glob("*.png")):
        csv_path = root / "tables" / f"{png_path.stem}.csv"
        if csv_path.exists():
            text = csv_path.read_text(encoding="utf-8")
            pairs.append((png_path.stem, png_path.read_bytes(), text))
    return table_examples_from_files(pairs)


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
