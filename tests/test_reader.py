"""Tests for the PDF reader pipeline (fixtures built with PyMuPDF, fake model)."""

from pathlib import Path

import pymupdf
from PIL import Image

from chartreader.models import FakeModel
from chartreader.reader import ChartResult, read_pdf
from chartreader.table import Table


def _draw_vector_chart(page: pymupdf.Page) -> None:
    page.draw_line((100, 100), (100, 400), color=(0, 0, 0), width=2)
    page.draw_line((100, 400), (500, 400), color=(0, 0, 0), width=2)
    for index, height in enumerate((50, 100, 150, 200, 250)):
        x0 = 130 + index * 70
        page.draw_rect(
            pymupdf.Rect(x0, 400 - height, x0 + 50, 400),
            color=(0, 0, 0),
            fill=(0.2, 0.4, 0.8),
        )


def _vector_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "charts.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    _draw_vector_chart(page)
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def _two_chart_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "two.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    _draw_vector_chart(page)
    page.draw_line((100, 450), (100, 750), color=(0, 0, 0), width=2)
    page.draw_line((100, 750), (500, 750), color=(0, 0, 0), width=2)
    page.draw_rect(
        pymupdf.Rect(130, 650, 180, 750),
        color=(0, 0, 0),
        fill=(0.8, 0.2, 0.2),
    )
    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_read_pdf_drops_non_charts(tmp_path: Path) -> None:
    pdf_path = _vector_pdf(tmp_path)
    model = FakeModel(chart=False)

    assert read_pdf(pdf_path, model) == []


def test_read_pdf_with_fake_model(tmp_path: Path) -> None:
    pdf_path = _vector_pdf(tmp_path)
    model = FakeModel()

    results = read_pdf(pdf_path, model)

    assert len(results) == 1
    result = results[0]
    assert isinstance(result, ChartResult)
    assert result.index == 1
    assert result.page == 1
    assert isinstance(result.image, Image.Image)
    assert result.image.mode == "RGB"
    assert result.table == Table(("a", "b"), (("x", "1"),))
    assert result.summary == "A fake summary."


def test_read_pdf_without_table_keeps_summary(tmp_path: Path) -> None:
    pdf_path = _vector_pdf(tmp_path)
    model = FakeModel(table_text="no table here")

    results = read_pdf(pdf_path, model)

    assert len(results) == 1
    assert results[0].table is None
    assert results[0].summary == "A fake summary."


def test_read_pdf_indexes_kept_charts_from_one(tmp_path: Path) -> None:
    pdf_path = _two_chart_pdf(tmp_path)

    class FirstSkipModel(FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0
            self.summary_tables: list[Table | None] = []

        def is_chart(self, image: Image.Image) -> bool:
            self.seen += 1
            return self.seen > 1

        def summarize(self, image: Image.Image, table: Table | None) -> str:
            self.summary_tables.append(table)
            return super().summarize(image, table)

    model = FirstSkipModel()

    results = read_pdf(pdf_path, model)

    assert model.seen == 2
    assert len(results) == 1
    assert results[0].index == 1
    assert model.summary_tables == [Table(("a", "b"), (("x", "1"),))]
