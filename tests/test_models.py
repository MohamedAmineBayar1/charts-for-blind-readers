"""Tests for the model interface, the fake backend and the optional HF backend."""

import os

import pytest
from PIL import Image

from chartreader.models import FakeModel, get_model, qa_prompt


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


@pytest.mark.skipif(
    not os.environ.get("CHARTREADER_HF_SMOKE"), reason="needs model download"
)
def test_hf_model_smoke():
    model = get_model("hf")
    answer = model.answer(Image.new("RGB", (64, 64), "white"), "What color is this?")
    assert isinstance(answer, str)
    assert answer != ""
