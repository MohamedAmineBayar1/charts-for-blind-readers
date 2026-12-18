"""Tests for SFT training data built from ChartQA train records (offline, in memory)."""

import io
import logging

from PIL import Image

import chartreader.train_data
from chartreader.data import ChartQAExample, ChartTableExample
from chartreader.models.base import qa_prompt, table_prompt
from chartreader.table import Table


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    return buffer.getvalue()


def _tables(count: int, split: str = "train") -> list[ChartTableExample]:
    png = _png_bytes()
    table = Table(("a", "b"), (("x", "1"),))
    return [ChartTableExample(f"{split}-t{i}", png, table) for i in range(count)]


def _qa(count: int, split: str = "train") -> list[ChartQAExample]:
    image = Image.new("RGB", (4, 4))
    return [
        ChartQAExample(f"{split}-q{i}", image, f"question {i}", str(i))
        for i in range(count)
    ]


def test_sft_from_qa_keeps_compressed_png_when_available():
    """Training on 28k questions must not hold 28k decoded images in memory."""
    png = _png_bytes()
    example = ChartQAExample("train-0", Image.open(io.BytesIO(png)), "q", "1", png=png)

    converted = chartreader.train_data.sft_from_qa([example])

    assert converted[0].png == png
    assert converted[0].image_obj is None
    assert converted[0].image.size == (4, 4)


def test_sft_from_tables_uses_eval_prompt_and_markdown():
    png = _png_bytes()
    table = Table(("Country", "Value"), (("A", "1"), ("B", "2")))
    examples = [ChartTableExample("chart-1", png, table)]

    converted = chartreader.train_data.sft_from_tables(examples)

    assert len(converted) == 1
    item = converted[0]
    assert item.id == "table:chart-1"
    assert item.task == "table"
    assert item.prompt == table_prompt()
    assert item.target == table.to_markdown()
    assert item.png == png
    assert item.image_obj is None
    assert item.image.size == (4, 4)


def test_sft_from_qa_uses_eval_prompt():
    image = Image.new("RGB", (4, 4))
    examples = [ChartQAExample("train-0", image, "How many?", "7")]

    converted = chartreader.train_data.sft_from_qa(examples)

    assert len(converted) == 1
    item = converted[0]
    assert item.id == "qa:train-0"
    assert item.task == "qa"
    assert item.prompt == qa_prompt("How many?")
    assert item.target == "7"
    assert item.png is None
    assert item.image_obj is image
    assert item.image is image


def test_skips_empty_tables_and_answers(caplog):
    tables = [
        ChartTableExample("empty", _png_bytes(), Table(("a", "b"), ())),
        ChartTableExample("full", _png_bytes(), Table(("a", "b"), (("x", "1"),))),
    ]
    image = Image.new("RGB", (4, 4))
    qa = [
        ChartQAExample("blank", image, "q", "  "),
        ChartQAExample("ok", image, "q", "1"),
    ]

    with caplog.at_level(logging.INFO):
        converted_tables = chartreader.train_data.sft_from_tables(tables)
        converted_qa = chartreader.train_data.sft_from_qa(qa)

    assert [item.id for item in converted_tables] == ["table:full"]
    assert [item.id for item in converted_qa] == ["qa:ok"]
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "skipped 1 with no rows" in messages
    assert "skipped 1 with empty answers" in messages


def test_build_mixture_sizes_and_determinism(monkeypatch):
    monkeypatch.setattr(
        chartreader.train_data, "load_chartqa_tables", lambda split: _tables(6)
    )
    monkeypatch.setattr(chartreader.train_data, "load_chartqa", lambda split: _qa(8))

    first = chartreader.train_data.build_mixture("train", 3, 4, 7)
    again = chartreader.train_data.build_mixture("train", 3, 4, 7)
    other_seed = chartreader.train_data.build_mixture("train", 3, 4, 8)
    qa_only = chartreader.train_data.build_mixture("train", 0, 2, 7)
    empty = chartreader.train_data.build_mixture("train", 0, 0, 7)

    assert len(first) == 7
    assert [item.id for item in first] == [item.id for item in again]
    assert [item.task for item in first].count("table") == 3
    assert [item.task for item in first].count("qa") == 4
    assert len({item.id for item in first}) == 7
    assert [item.id for item in first] != [item.id for item in other_seed]
    assert [item.task for item in qa_only] == ["qa", "qa"]
    assert empty == []


def test_build_mixture_only_requested_split(monkeypatch):
    splits: list[str] = []

    def load_tables(split: str) -> list[ChartTableExample]:
        splits.append(split)
        return _tables(4, split)

    def load_qa(split: str) -> list[ChartQAExample]:
        splits.append(split)
        return _qa(4, split)

    monkeypatch.setattr(chartreader.train_data, "load_chartqa_tables", load_tables)
    monkeypatch.setattr(chartreader.train_data, "load_chartqa", load_qa)

    mixture = chartreader.train_data.build_mixture("train", 2, 2, 0)

    assert splits == ["train", "train"]
    source_ids = {f"table:{item.id}" for item in _tables(4, "train")}
    source_ids |= {f"qa:{item.id}" for item in _qa(4, "train")}
    assert len(mixture) == 4
    assert {item.id for item in mixture} <= source_ids
