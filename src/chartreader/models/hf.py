"""Optional Hugging Face vision-language model backend."""

from typing import Any

from PIL import Image

from chartreader.models.base import ChartModel, qa_prompt


class HFModel:
    """Run greedy image question answering with a Transformers model."""

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", adapter_id: str | None = None,
                 load_in_4bit: bool = False, max_new_tokens: int = 16) -> None:
        """Load model and processor; optional dependencies are imported lazily."""
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError("HF backend requires the 'hf' extra: torch and transformers") from exc
        if load_in_4bit:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise ImportError("4-bit loading requires bitsandbytes, which is not an approved dependency") from exc
        self.model_id = model_id
        self.adapter_id = adapter_id
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id)
        if adapter_id:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError("Adapters require the optional peft package") from exc
            self.model = PeftModel.from_pretrained(self.model, adapter_id)
        self.torch = torch

    def answer(self, image: Image.Image, question: str) -> str:
        """Generate a greedy answer and return only newly generated text."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": qa_prompt(question)}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt")
        output = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def get_model(name: str, **kwargs: Any) -> ChartModel:
    """Construct a supported model backend."""
    if name == "fake":
        return FakeModel(**kwargs)
    if name == "hf":
        return HFModel(**kwargs)
    raise ValueError(f"Unknown model backend: {name}")


from chartreader.models.fake import FakeModel
