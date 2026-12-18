"""Tests for model-free SFT chat building, label masking and collation."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from chartreader.sft import (
    SFTCollator,
    chat_messages,
    mask_prompt_labels,
    truncate_target_ids,
)


@dataclass
class FakeExample:
    """Minimal stand-in for an SFTExample with the three fields the collator needs."""

    prompt: str
    target: str
    image: Image.Image


class FakeProcessor:
    """Character tokenizer with a deterministic chat template and 4 image tokens."""

    def __init__(self) -> None:
        self.tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        if tokenize:
            raise AssertionError("tokenize=False expected")
        parts: list[str] = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                items = []
                for part in content:
                    if part["type"] == "image":
                        items.append("<image>")
                    else:
                        items.append(part["text"])
                text = "".join(items)
            else:
                text = content
            if message["role"] == "user":
                parts.append(f"<user>{text}")
            else:
                parts.append(f"<assistant>{text}")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def __call__(
        self,
        text: list[str],
        images: list[Image.Image] | None = None,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        ids = self._tokenize(text[0])
        image = images[0] if images else None
        result: dict[str, Any] = {
            "input_ids": [ids],
            "attention_mask": [[1] * len(ids)],
        }
        if image is not None:
            result["pixel_values"] = [[image.width, image.height]]
            result["image_grid_thw"] = [[1, 1, 1]]
        return result

    @staticmethod
    def _tokenize(text: str) -> list[int]:
        ids: list[int] = []
        index = 0
        while index < len(text):
            if text.startswith("<image>", index):
                ids.extend([1, 1, 1, 1])
                index += len("<image>")
            else:
                ids.append(ord(text[index]))
                index += 1
        return ids


def test_chat_messages_with_and_without_target():
    messages = chat_messages("What is the value?", "42")
    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "What is the value?"},
            ],
        },
        {"role": "assistant", "content": "42"},
    ]
    assert chat_messages("What is the value?", None) == messages[:1]


def test_mask_prompt_labels():
    input_ids = [5, 6, 7, 8, 9, 0, 0]
    labels = mask_prompt_labels(input_ids, prompt_length=3, pad_id=0)
    assert labels == [-100, -100, -100, 8, 9, -100, -100]


def test_truncate_target_ids_keeps_eos():
    assert truncate_target_ids([5, 6, 7], max_tokens=5, eos_id=2) == [5, 6, 7, 2]
    assert truncate_target_ids([5, 6, 7], max_tokens=3, eos_id=2) == [5, 6, 2]
    assert truncate_target_ids([5, 6, 2], max_tokens=5, eos_id=2) == [5, 6, 2]
    assert truncate_target_ids([5, 6, 7, 2], max_tokens=3, eos_id=2) == [5, 6, 2]
    assert truncate_target_ids([5, 6], max_tokens=1, eos_id=2) == [2]


def test_collator_masks_prompt_with_fake_processor():
    processor = FakeProcessor()
    collator = SFTCollator(processor, max_target_tokens=512, return_tensors=False)
    image = Image.new("RGB", (2, 3))
    batch = [FakeExample("Q?", "42", image)]
    output = collator(batch)
    prompt_length = len("<user>") + 4 + len("Q?") + len("<assistant>")
    assert output["input_ids"] == [
        processor._tokenize("<user><image>Q?<assistant>") + [ord("4"), ord("2"), 2]
    ]
    assert output["labels"] == [
        [-100] * prompt_length + [ord("4"), ord("2"), 2]
    ]
    assert output["attention_mask"] == [[1] * (prompt_length + 3)]
    assert output["pixel_values"] == [[2, 3]]
    assert output["image_grid_thw"] == [[1, 1, 1]]


def test_collator_pads_batch_and_truncates_targets():
    processor = FakeProcessor()
    collator = SFTCollator(processor, max_target_tokens=3, return_tensors=False)
    batch = [
        FakeExample("Q", "42", Image.new("RGB", (2, 3))),
        FakeExample("Q", "7", Image.new("RGB", (3, 3))),
    ]
    output = collator(batch)
    prompt_length = len("<user>") + 4 + len("Q") + len("<assistant>")
    batch_length = prompt_length + 3
    prefix = processor._tokenize("<user><image>Q<assistant>")
    assert output["input_ids"][0] == prefix + [ord("4"), ord("2"), 2]
    assert output["labels"][0] == [-100] * prompt_length + [ord("4"), ord("2"), 2]
    assert len(output["input_ids"][0]) == batch_length
    assert output["input_ids"][1] == prefix + [ord("7"), 2, 0]
    assert output["labels"][1] == [-100] * prompt_length + [ord("7"), 2, -100]
    assert len(output["input_ids"][1]) == batch_length
    assert output["attention_mask"] == [
        [1] * batch_length,
        [1] * (batch_length - 1) + [0],
    ]
    assert output["pixel_values"] == [[2, 3], [3, 3]]
    assert output["image_grid_thw"] == [[1, 1, 1], [1, 1, 1]]


class QwenLikeProcessor(FakeProcessor):
    """Ends each turn like Qwen's template: an end-of-turn token (id 2), then a newline."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        if not add_generation_prompt:
            text += "\x02\n"  # "\x02" tokenizes to 2, the eos id
        return text


def test_collator_drops_template_tokens_after_end_of_turn():
    collator = SFTCollator(QwenLikeProcessor(), return_tensors=False)
    output = collator([FakeExample("Q", "42", Image.new("RGB", (2, 3)))])
    assert output["input_ids"][0][-3:] == [ord("4"), ord("2"), 2]
    assert output["labels"][0][-3:] == [ord("4"), ord("2"), 2]


class MismatchedProcessor(FakeProcessor):
    """Writes the prompt differently with and without the answer."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(messages, tokenize, add_generation_prompt)
        return text if add_generation_prompt else "#" + text


def test_collator_rejects_prompt_that_is_not_a_prefix():
    collator = SFTCollator(MismatchedProcessor(), return_tensors=False)
    with pytest.raises(ValueError, match="prefix"):
        collator([FakeExample("Q", "42", Image.new("RGB", (2, 3)))])


class TokenTypeProcessor(QwenLikeProcessor):
    """Also returns a per-token key, like Qwen3-VL's mm_token_type_ids (1 = image token)."""

    def __call__(self, text, images=None, return_tensors=None):
        result = super().__call__(text, images, return_tensors)
        ids = result["input_ids"][0]
        result["mm_token_type_ids"] = [[1 if token == 1 else 0 for token in ids]]
        return result


def test_collator_pads_per_token_keys_with_the_sequence():
    collator = SFTCollator(TokenTypeProcessor(), max_target_tokens=2, return_tensors=False)
    batch = [
        FakeExample("Q", "4242", Image.new("RGB", (2, 3))),
        FakeExample("Q", "", Image.new("RGB", (2, 3))),
    ]
    output = collator(batch)
    for row, ids in zip(output["mm_token_type_ids"], output["input_ids"]):
        assert len(row) == len(ids)
        assert row == [1 if token == 1 else 0 for token in ids]
    assert output["pixel_values"] == [[2, 3], [2, 3]]
