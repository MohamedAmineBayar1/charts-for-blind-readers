"""Table representation and tolerant parsing helpers."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    """A table with one header row and zero or more data rows."""

    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def to_markdown(self) -> str:
        """Return this table as a Markdown pipe table."""
        lines = ["| " + " | ".join(self.header) + " |"]
        lines.append("| " + " | ".join("---" for _ in self.header) + " |")
        lines.extend("| " + " | ".join(row) + " |" for row in self.rows)
        return "\n".join(lines)


def _cells(line: str, delimiter: str) -> list[str]:
    """Split one row on the table's delimiter ('|' for Markdown, ',' for CSV)."""
    if delimiter == "|":
        return [cell.strip() for cell in line.strip().strip("|").split("|")]
    return [cell.strip() for cell in next(csv.reader([line]))]


def _separator(cells: list[str]) -> bool:
    """Return whether cells form a Markdown header separator such as '| --- | :-: |'."""
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def parse_table(text: str) -> Table | None:
    """Find the table in model output, ignoring prose around it.

    The delimiter is '|' when any line contains one, otherwise ','. The table is the run of
    lines from the first to the last line containing the delimiter, so prose before or after
    it is dropped while short rows inside it are kept. Rows are padded with "" or truncated to
    the header width. Returns None without a header and at least one data row.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    delimiter = "|" if any("|" in line for line in lines) else ","
    marked = [i for i, line in enumerate(lines) if delimiter in line]
    if not marked:
        return None

    rows: list[list[str]] = []
    for line in lines[marked[0]:marked[-1] + 1]:
        cells = _cells(line, delimiter)
        if not _separator(cells):
            rows.append(cells)
    if len(rows) < 2 or len(rows[0]) < 2:
        return None

    width = len(rows[0])
    data = tuple(tuple((row + [""] * width)[:width]) for row in rows[1:])
    return Table(tuple(rows[0]), data)


def table_from_csv(text: str) -> Table:
    """Parse CSV text into a table, preserving quoted commas."""
    rows = [tuple(cell.strip() for cell in row) for row in csv.reader(io.StringIO(text))]
    rows = [row for row in rows if row]
    if not rows:
        return Table((), ())
    width = len(rows[0])
    return Table(rows[0], tuple(tuple((row + ("",) * width)[:width]) for row in rows[1:]))
