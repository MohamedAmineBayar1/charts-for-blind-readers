"""Read charts out of a PDF: find candidates, keep real charts, extract tables and summarize."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chartreader.models.base import ChartModel
from chartreader.pdf import find_chart_candidates
from chartreader.table import Table, parse_table


@dataclass(frozen=True)
class ChartResult:
    """One chart kept from a PDF, with its optional data table and spoken summary."""

    index: int
    page: int
    image: Image.Image
    table: Table | None
    summary: str


def read_pdf(pdf_path: Path, model: ChartModel) -> list[ChartResult]:
    """Find chart candidates in a PDF, keep real charts, and read each one.

    Candidates rejected by `model.is_chart` are dropped before table extraction
    and summarization. Each kept chart is numbered from 1 in document order.
    """
    results: list[ChartResult] = []
    for candidate in find_chart_candidates(pdf_path):
        if not model.is_chart(candidate.image):
            continue
        table = parse_table(model.to_table(candidate.image))
        summary = model.summarize(candidate.image, table)
        results.append(
            ChartResult(
                index=len(results) + 1,
                page=candidate.page,
                image=candidate.image,
                table=table,
                summary=summary,
            )
        )
    return results
