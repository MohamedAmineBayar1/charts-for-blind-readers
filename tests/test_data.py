"""Tests for in-memory ChartQA record conversion, sampling and table loading."""

import io

from PIL import Image

from chartreader.data import (
    examples_from_records,
    sample,
    table_examples_from_files,
)
from chartreader.table import Table


def test_examples_from_records_ids_and_answer():
    records = [{"image": Image.new("RGB", (4, 4)), "query": "q", "label": ["a"]} for _ in range(2)]
    examples = examples_from_records(records, "test")
    assert [example.id for example in examples] == ["test-0", "test-1"]
    assert examples[0].answer == "a"


def test_examples_from_records_keeps_undecoded_image_bytes():
    """Hub records loaded with decode=False carry PNG bytes; images stay compressed."""
    buffer = io.BytesIO()
    Image.new("RGB", (6, 4)).save(buffer, format="PNG")
    png = buffer.getvalue()
    records = [{"image": {"bytes": png, "path": None}, "query": "q", "label": ["a"]}]

    example = examples_from_records(records, "train")[0]

    assert example.id == "train-0"
    assert example.png == png
    assert example.image.size == (6, 4)


def test_sample_is_deterministic():
    records = [{"image": Image.new("RGB", (4, 4)), "query": str(i), "label": ["a"]} for i in range(50)]
    examples = examples_from_records(records, "test")
    assert [item.id for item in sample(examples, 10, 7)] == [item.id for item in sample(examples, 10, 7)]
    assert [item.id for item in sample(examples, 10, 7)] != [item.id for item in sample(examples, 10, 8)]


def test_sample_n_larger_than_data_returns_all():
    records = [{"image": Image.new("RGB", (4, 4)), "query": str(i), "label": ["a"]} for i in range(3)]
    examples = examples_from_records(records, "test")
    assert sample(examples, 5, 0) == examples


def test_sample_none_returns_all():
    records = [{"image": Image.new("RGB", (4, 4)), "query": "q", "label": ["a"]}]
    examples = examples_from_records(records, "test")
    assert sample(examples, None, 0) == examples


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_table_examples_from_files_sorted_ids():
    png = _png_bytes()
    pairs = [("png/002.png", png, "a,b\n1,2"), ("png/001.png", png, "a,b\n3,4")]
    examples = table_examples_from_files(pairs)
    assert [example.id for example in examples] == ["001", "002"]
    assert examples[0].image.size == (4, 4)


def test_table_examples_parse_csv():
    csv_text = 'Country,"Share of children who are wasted, 2010"\nA,1'
    examples = table_examples_from_files([("chart.png", _png_bytes(), csv_text)])
    assert examples[0].table == Table(
        ("Country", "Share of children who are wasted, 2010"), (("A", "1"),)
    )
