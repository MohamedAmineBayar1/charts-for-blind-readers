"""Tests for in-memory ChartQA record conversion and sampling."""

from PIL import Image

from chartreader.data import examples_from_records, sample


def test_examples_from_records_ids_and_answer():
    records = [{"image": Image.new("RGB", (4, 4)), "query": "q", "label": ["a"]} for _ in range(2)]
    examples = examples_from_records(records, "test")
    assert [example.id for example in examples] == ["test-0", "test-1"]
    assert examples[0].answer == "a"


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
