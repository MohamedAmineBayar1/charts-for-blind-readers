"""Tests for model protocol helpers and fake backend."""

from PIL import Image
import pytest

from chartreader.models import FakeModel, get_model, qa_prompt


def test_fake_model_answers():
    assert FakeModel({"q": "yes"}).answer(Image.new("RGB", (1, 1)), "q") == "yes"


def test_get_model_fake():
    assert get_model("fake").model_id == "fake"


def test_get_model_unknown_raises():
    with pytest.raises(ValueError):
        get_model("unknown")


def test_qa_prompt_contains_question():
    assert "How many?" in qa_prompt("How many?")
