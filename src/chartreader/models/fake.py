"""Deterministic fake backend for tests and smoke runs."""

from PIL import Image


class FakeModel:
    """Return configured answers without running inference."""

    model_id = "fake"
    adapter_id = None

    def __init__(self, answers: dict[str, str] | None = None, default: str = "0") -> None:
        """Create a fake model with question keyed answers."""
        self.answers = answers or {}
        self.default = default

    def answer(self, image: Image.Image, question: str) -> str:
        """Return the configured answer for a question."""
        return self.answers.get(question, self.default)
