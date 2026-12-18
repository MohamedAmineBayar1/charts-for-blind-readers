"""Deterministic fake backend for tests and smoke runs."""

from PIL import Image

from chartreader.table import Table


class FakeModel:
    """Return configured answers without running inference."""

    model_id = "fake"
    adapter_id = None

    def __init__(
        self,
        answers: dict[str, str] | None = None,
        default: str = "0",
        table_text: str = "| a | b |\n|---|---|\n| x | 1 |",
        summary: str = "A fake summary.",
        chart: bool = True,
    ) -> None:
        """Create a fake model with question keyed answers and canned chart output."""
        self.answers = answers or {}
        self.default = default
        self.table_text = table_text
        self.summary = summary
        self.chart = chart

    def answer(self, image: Image.Image, question: str) -> str:
        """Return the configured answer for a question."""
        return self.answers.get(question, self.default)

    def is_chart(self, image: Image.Image) -> bool:
        """Return the configured chart flag."""
        return self.chart

    def to_table(self, image: Image.Image) -> str:
        """Return the configured table text."""
        return self.table_text

    def summarize(self, image: Image.Image, table: Table | None) -> str:
        """Return the configured summary, whatever the table says."""
        return self.summary
