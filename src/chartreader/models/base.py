"""Shared model interface and prompt definition."""

from typing import Protocol

from PIL import Image

PROMPT_VERSION = "qa-v1"


def qa_prompt(question: str) -> str:
    """Build the versioned single-answer prompt for chart questions."""
    return f"Answer the question about this chart with a single word or number only.\nQuestion: {question}"


class ChartModel(Protocol):
    """Interface implemented by chart question answering backends."""

    model_id: str
    adapter_id: str | None

    def answer(self, image: Image.Image, question: str) -> str:
        """Answer a question about a chart image."""
