"""Optional Hugging Face vision-language model backend (needs the `hf` extra)."""

from __future__ import annotations

from typing import Any, Optional

from PIL import Image

from chartreader.models.base import (
    chartcheck_prompt,
    is_chart_reply,
    qa_prompt,
    summary_prompt,
    table_prompt,
)
from chartreader.table import Table

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
TABLE_TOKENS = 512
SUMMARY_TOKENS = 160
CHARTCHECK_TOKENS = 4


class HFModel:
    """Greedy chart reading (Q&A, tables, summaries, chart check) with a Transformers model."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_id: Optional[str] = None,
        load_in_4bit: bool = False,
        max_new_tokens: int = 16,
    ) -> None:
        """Load processor and model on the GPU when one is available; imports are lazy."""
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "The hf backend needs the 'hf' extra: pip install -e \".[hf]\""
            ) from exc
        if load_in_4bit:
            raise ImportError(
                "4-bit loading needs bitsandbytes, which is not an approved dependency yet."
            )

        self.model_id = model_id
        self.adapter_id = adapter_id
        self.max_new_tokens = max_new_tokens
        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype="auto", device_map="auto"
        )
        if adapter_id:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError(
                    "Loading a LoRA adapter needs peft (planned for Milestone 3)."
                ) from exc
            self.model = PeftModel.from_pretrained(self.model, adapter_id)
        self.model.eval()

    def _generate(self, image: Image.Image, prompt: str, max_new_tokens: int) -> str:
        """Run one greedy generation for `prompt` and return only the new text."""
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[chat], images=[image], return_tensors="pt")
        inputs = inputs.to(self.model.device)
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=max_new_tokens
            )
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

    def answer(self, image: Image.Image, question: str) -> str:
        """Return only the newly generated answer text."""
        return self._generate(image, qa_prompt(question), self.max_new_tokens)

    def is_chart(self, image: Image.Image) -> bool:
        """Return whether the model replies 'yes' to the chart check prompt."""
        reply = self._generate(image, chartcheck_prompt(), CHARTCHECK_TOKENS)
        return is_chart_reply(reply)

    def to_table(self, image: Image.Image) -> str:
        """Return the model's raw Markdown table text for the chart."""
        return self._generate(image, table_prompt(), TABLE_TOKENS)

    def summarize(self, image: Image.Image, table: Optional[Table]) -> str:
        """Return the model's spoken-style summary, giving it the table when known."""
        markdown = table.to_markdown() if table is not None else None
        return self._generate(image, summary_prompt(markdown), SUMMARY_TOKENS)
