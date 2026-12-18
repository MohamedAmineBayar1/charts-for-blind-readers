"""Model-free SFT chat building, label masking and collation."""

from __future__ import annotations

from typing import Any, Protocol

from PIL import Image


class SFTExampleLike(Protocol):
    """Fields the SFT collator reads from a training example."""

    image: Image.Image
    prompt: str
    target: str


def chat_messages(prompt: str, target: str | None) -> list[dict[str, Any]]:
    """Build the chat used by HFModel._generate, with an optional assistant target."""
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages


def mask_prompt_labels(
    input_ids: list[int], prompt_length: int, pad_id: int
) -> list[int]:
    """Return labels that keep only non-pad tokens after the prompt in the loss."""
    labels: list[int] = []
    for index, token_id in enumerate(input_ids):
        if index < prompt_length or token_id == pad_id:
            labels.append(-100)
        else:
            labels.append(token_id)
    return labels


def truncate_target_ids(
    target_ids: list[int], max_tokens: int, eos_id: int
) -> list[int]:
    """Keep at most `max_tokens` target ids and always end with `eos_id`."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if target_ids and target_ids[-1] == eos_id:
        body = target_ids[:-1]
    else:
        body = target_ids
    return body[: max_tokens - 1] + [eos_id]


def _as_plain(value: Any) -> Any:
    """Convert tensors and arrays to nested Python lists."""
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_as_plain(item) for item in value]
    return value


def _concatenate(values: list[Any]) -> list[Any]:
    """Concatenate per-example batch-like values along their first dimension."""
    combined: list[Any] = []
    for value in values:
        if isinstance(value, list):
            combined.extend(value)
        else:
            combined.append(value)
    return combined


def _is_per_token(value: Any, sequence_length: int) -> bool:
    """Whether a processor output holds one value per token of a single sequence."""
    return (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], list)
        and len(value[0]) == sequence_length
        and sequence_length > 1
    )


class SFTCollator:
    """Tokenize SFT examples into padded batches with masked prompt labels."""

    def __init__(
        self,
        processor: Any,
        max_target_tokens: int = 512,
        return_tensors: bool = True,
    ) -> None:
        """Store the HF-style processor and truncation options."""
        self.processor = processor
        self.max_target_tokens = max_target_tokens
        self.return_tensors = return_tensors

    def __call__(self, batch: list[SFTExampleLike]) -> dict[str, Any]:
        """Build inputs, attention mask, masked labels and vision tensors."""
        tokenizer = self.processor.tokenizer
        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id
        sequences: list[list[int]] = []
        labels: list[list[int]] = []
        extra_keys: set[str] = set()
        extra_values: dict[str, list[Any]] = {}
        per_token: dict[str, list[list[int]]] = {}
        for example in batch:
            prompt_chat = self.processor.apply_chat_template(
                chat_messages(example.prompt, None),
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_inputs = self.processor(
                text=[prompt_chat],
                images=[example.image],
                return_tensors=None,
            )
            prompt_ids = _as_plain(prompt_inputs["input_ids"])[0]
            prompt_length = len(prompt_ids)
            full_chat = self.processor.apply_chat_template(
                chat_messages(example.prompt, example.target),
                tokenize=False,
                add_generation_prompt=False,
            )
            full_inputs = self.processor(
                text=[full_chat],
                images=[example.image],
                return_tensors=None,
            )
            full_ids = _as_plain(full_inputs["input_ids"])[0]
            if list(full_ids[:prompt_length]) != list(prompt_ids):
                raise ValueError(
                    "chat template: the prompt is not a prefix of the full chat, "
                    "so the answer tokens cannot be located for label masking"
                )
            input_ids = list(full_ids[:prompt_length])
            answer_ids = list(full_ids[prompt_length:])
            # The template may add tokens after the end-of-turn token (Qwen adds a
            # newline); the model should learn to stop at end-of-turn, so cut there.
            if eos_id in answer_ids:
                answer_ids = answer_ids[: answer_ids.index(eos_id) + 1]
            target_ids = truncate_target_ids(answer_ids, self.max_target_tokens, eos_id)
            input_ids.extend(target_ids)
            sequences.append(input_ids)
            labels.append(mask_prompt_labels(input_ids, prompt_length, pad_id))
            for key, value in full_inputs.items():
                if key in ("input_ids", "attention_mask"):
                    continue
                plain = _as_plain(value)
                if _is_per_token(plain, len(full_ids)):
                    # One value per token (e.g. Qwen's mm_token_type_ids): follow the
                    # truncated sequence; appended end tokens are text, so they get 0.
                    row = list(plain[0][: len(input_ids)])
                    per_token.setdefault(key, []).append(row + [0] * (len(input_ids) - len(row)))
                    continue
                extra_keys.add(key)
                extra_values.setdefault(key, []).append(plain)
        max_length = max(len(ids) for ids in sequences)
        padded_ids: list[list[int]] = []
        padded_labels: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for ids, example_labels in zip(sequences, labels):
            pad_count = max_length - len(ids)
            padded_ids.append(ids + [pad_id] * pad_count)
            padded_labels.append(example_labels + [-100] * pad_count)
            attention_mask.append([1] * len(ids) + [0] * pad_count)
        result: dict[str, Any] = {
            "input_ids": padded_ids,
            "attention_mask": attention_mask,
            "labels": padded_labels,
        }
        for key in sorted(per_token):
            result[key] = [row + [0] * (max_length - len(row)) for row in per_token[key]]
        for key in sorted(extra_keys):
            result[key] = _concatenate(extra_values[key])
        return self._maybe_tensors(result)

    def _maybe_tensors(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Convert lists to torch tensors when requested (torch is then required)."""
        if not self.return_tensors:
            return batch
        import torch

        return {key: torch.tensor(value) for key, value in batch.items()}
