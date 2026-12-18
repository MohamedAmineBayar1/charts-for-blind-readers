"""Shared model interface and prompt definition."""

from typing import Protocol

from PIL import Image

from chartreader.table import Table

PROMPT_VERSION = "qa-v1"
TABLE_PROMPT_VERSION = "table-v1"
SUMMARY_PROMPT_VERSION = "summary-v1"
CHARTCHECK_PROMPT_VERSION = "chartcheck-v2"
# v1 listed chart types "(bar, line, ...)"; Qwen3-VL-2B then replied with the type ("bar")
# instead of yes/no, so real charts were dropped. Replies naming a chart type count as yes.
_CHART_WORDS = ("yes", "bar", "line", "pie", "scatter", "area", "chart", "graph", "histogram")


def qa_prompt(question: str) -> str:
    """Build the versioned single-answer prompt for chart questions."""
    return f"Answer the question about this chart with a single word or number only.\nQuestion: {question}"


def table_prompt() -> str:
    """Build the versioned chart-to-table prompt."""
    return (
        "Extract the data shown in this chart as a Markdown table. "
        "Use the chart's labels as the header and first column. Output only the table."
    )


def summary_prompt(table_markdown: str | None = None) -> str:
    """Build the versioned spoken-summary prompt, including the table when given."""
    lines = [
        "Describe this chart in 2-3 sentences of plain spoken English for a blind listener.",
        "Lead with the main trend and name the largest and smallest values with their numbers.",
        'Do not use visual words such as "as you can see" or "shown here".',
    ]
    if table_markdown:
        lines.append(f"The chart's data table:\n{table_markdown}")
    return "\n".join(lines)


def chartcheck_prompt() -> str:
    """Build the versioned yes/no prompt that keeps only real data charts."""
    return (
        "Does this image show a chart or graph that plots data values? "
        "Reply with one word: yes or no."
    )


def is_chart_reply(reply: str) -> bool:
    """Interpret a chart-check reply: 'yes', or a chart type such as 'bar', means a chart."""
    words = reply.strip().lower().replace(".", " ").replace(",", " ").split()
    return bool(words) and words[0] in _CHART_WORDS


class ChartModel(Protocol):
    """Interface implemented by chart question answering backends."""

    model_id: str
    adapter_id: str | None

    def answer(self, image: Image.Image, question: str) -> str:
        """Answer a question about a chart image."""

    def is_chart(self, image: Image.Image) -> bool:
        """Return whether the image is a data chart worth reading."""

    def to_table(self, image: Image.Image) -> str:
        """Extract the chart's data as raw Markdown table text."""

    def summarize(self, image: Image.Image, table: Table | None) -> str:
        """Write a short spoken-style summary of the chart, using `table` when given."""
