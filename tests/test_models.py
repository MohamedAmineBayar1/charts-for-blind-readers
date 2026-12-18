"""Tests for the model interface, the fake backend and the optional HF backend."""

import os

import pytest
from PIL import Image

from chartreader.models import (
    FakeModel,
    chartcheck_prompt,
    get_model,
    qa_prompt,
    summary_prompt,
)
from chartreader.table import Table, parse_table


def test_fake_model_answers():
    model = FakeModel({"q": "yes"})
    assert model.answer(Image.new("RGB", (1, 1)), "q") == "yes"
    assert model.answer(Image.new("RGB", (1, 1)), "other") == "0"


def test_get_model_fake():
    assert get_model("fake").model_id == "fake"


def test_get_model_unknown_raises():
    with pytest.raises(ValueError):
        get_model("unknown")


def test_qa_prompt_contains_question():
    assert "How many?" in qa_prompt("How many?")


def test_fake_model_table_and_summary():
    image = Image.new("RGB", (1, 1))
    model = FakeModel()
    table_text = model.to_table(image)
    assert table_text == "| a | b |\n|---|---|\n| x | 1 |"
    assert model.summarize(image, parse_table(table_text)) == "A fake summary."
    assert model.is_chart(image) is True
    assert FakeModel(chart=False).is_chart(image) is False


def test_summary_prompt_includes_table():
    table = Table(("Country", "Share"), (("A", "1"),))
    assert "| Country | Share |" in summary_prompt(table.to_markdown())
    assert "|" not in summary_prompt(None)


def test_chartcheck_prompt_is_yes_no():
    assert chartcheck_prompt().endswith("Answer yes or no.")


@pytest.mark.skipif(
    not os.environ.get("CHARTREADER_HF_SMOKE"), reason="needs model download"
)
def test_hf_model_smoke():
    model = get_model("hf")
    answer = model.answer(Image.new("RGB", (64, 64), "white"), "What color is this?")
    assert isinstance(answer, str)
    assert answer != ""
