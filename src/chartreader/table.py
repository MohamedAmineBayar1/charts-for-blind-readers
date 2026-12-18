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


def _cells(line: str) -> list[str]:
    """Split a pipe row, or parse a comma-delimited row when appropriate."""
    if "|" in line:
        value = line.strip().strip("|")
        return [cell.strip() for cell in value.split("|")]
    return next(csv.reader([line]))


def _separator(cells: list[str]) -> bool:
    """Return whether cells form a Markdown header separator."""
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells)


def parse_table(text: str) -> Table | None:
    """Find a pipe or CSV table in text, padding or truncating ragged rows."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if rows and "|" not in stripped and "," not in stripped and len(stripped.split()) > 1:
            continue
        if "|" not in stripped and "," not in stripped and not rows:
            continue
        cells = _cells(stripped)
        if _separator(cells):
            continue
        if len(cells) >= 2 or rows:
            rows.append(cells)
    if len(rows) < 2:
        return None
    width = len(rows[0])
    header = tuple(rows[0][:width])
    data = tuple(tuple((row + [""] * width)[:width]) for row in rows[1:])
    return Table(header, data)


def table_from_csv(text: str) -> Table:
    """Parse CSV text into a table, preserving quoted commas."""
    rows = [tuple(cell.strip() for cell in row) for row in csv.reader(io.StringIO(text))]
    rows = [row for row in rows if row]
    if not rows:
        return Table((), ())
    width = len(rows[0])
    return Table(rows[0], tuple(tuple((row + ("",) * width)[:width]) for row in rows[1:]))
