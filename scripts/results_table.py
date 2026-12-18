"""Render Markdown summary tables from evaluation metrics files."""

import json
import sys
from pathlib import Path

QA = "qa"
TABLE = "table"
QA_COLUMNS = ["Model", "Adapter", "Prompt", "Split", "N", "Relaxed acc. (%)", "Commit"]
TABLE_COLUMNS = [
    "Model", "Adapter", "Prompt", "Split", "N", "Precision", "Recall", "F1", "F1, % ignored",
    "Commit",
]
_RIGHT_ALIGNED = {"N", "Relaxed acc. (%)", "Precision", "Recall", "F1", "F1, % ignored"}


def _header(columns: list[str]) -> list[str]:
    """Return the Markdown header row and separator row for `columns`."""
    separator = ["---:" if column in _RIGHT_ALIGNED else "---" for column in columns]
    return ["| " + " | ".join(columns) + " |", "| " + " | ".join(separator) + " |"]


def _sort_key(row: dict) -> tuple[str, str]:
    """Sort runs by model, then adapter."""
    return (row["model_id"], row["adapter_id"] or "")


def _qa_row(row: dict) -> str:
    """Render one question-answering run as a Markdown table row."""
    return (f"| {row['model_id']} | {row['adapter_id'] or ''} | {row['prompt_version']} | "
            f"{row['split']} | {row['n_scored']} | {row['relaxed_accuracy'] * 100:.1f} | "
            f"{row['git_commit'][:7]} |")


def _table_row(row: dict) -> str:
    """Render one chart-to-table run as a Markdown table row."""
    loose = row.get("rms_f1_pct_insensitive")
    loose_text = "n/a" if loose is None else f"{loose * 100:.1f}"
    return (f"| {row['model_id']} | {row['adapter_id'] or ''} | {row['prompt_version']} | "
            f"{row['split']} | {row['n_scored']} | {row['rms_precision'] * 100:.1f} | "
            f"{row['rms_recall'] * 100:.1f} | {row['rms_f1'] * 100:.1f} | {loose_text} | "
            f"{row['git_commit'][:7]} |")


def build_table(results_dir: Path) -> str:
    """Build Markdown tables from run metrics files: QA first, then chart-to-table.

    Runs without a `task` key are question-answering runs from before tasks were recorded.
    Sections with no runs are left out.
    """
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in results_dir.glob("*/metrics.json")
    ]
    qa_rows = sorted((row for row in rows if row.get("task", QA) == QA), key=_sort_key)
    table_rows = sorted((row for row in rows if row.get("task") == TABLE), key=_sort_key)
    sections = []
    if qa_rows:
        sections.append("\n".join([*_header(QA_COLUMNS), *map(_qa_row, qa_rows)]))
    if table_rows:
        table = "\n".join([*_header(TABLE_COLUMNS), *map(_table_row, table_rows)])
        sections.append(f"**Chart-to-table (RMS-F1 %)**\n\n{table}")
    return "\n\n".join(sections)


if __name__ == "__main__":
    print(build_table(Path(sys.argv[1])))
