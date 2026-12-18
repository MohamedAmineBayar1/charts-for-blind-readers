"""Tests for finding chart candidates in PDFs with PyMuPDF."""

import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from chartreader.pdf import ChartCandidate, find_chart_candidates


def _png_bytes(size: tuple[int, int] = (300, 200), color: str = "red") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _insert_image(page: pymupdf.Page, rect: pymupdf.Rect, color: str = "red") -> None:
    page.insert_image(rect, stream=_png_bytes(color=color))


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


def test_finds_embedded_chart_image(tmp_path: Path) -> None:
    pdf_path = tmp_path / "image.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    _insert_image(page, pymupdf.Rect(72, 72, 372, 272))
    doc.save(pdf_path)
    doc.close()

    candidates = find_chart_candidates(pdf_path)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert isinstance(candidate, ChartCandidate)
    assert candidate.page == 1
    assert candidate.source == "image"
    assert candidate.bbox == pytest.approx((72.0, 72.0, 372.0, 272.0))
    assert isinstance(candidate.image, Image.Image)
    assert candidate.image.mode == "RGB"
    assert candidate.image.size == (600, 400)


def test_finds_vector_chart(tmp_path: Path) -> None:
    pdf_path = tmp_path / "vector.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    _draw_vector_chart(page)
    doc.save(pdf_path)
    doc.close()

    candidates = find_chart_candidates(pdf_path)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.page == 1
    assert candidate.source == "vector"
    # Drawings span (100, 100, 500, 400); the 36 pt label margin is added on every side.
    assert candidate.bbox == pytest.approx((64.0, 64.0, 536.0, 436.0))
    assert isinstance(candidate.image, Image.Image)
    assert candidate.image.mode == "RGB"
    assert candidate.image.size == (944, 744)


def test_vector_chart_keeps_axis_labels(tmp_path: Path) -> None:
    """Axis labels are text, not drawings: the rendered region must still contain them."""
    pdf_path = tmp_path / "labels.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    _draw_vector_chart(page)
    page.insert_text((140, 420), "Q1")
    page.insert_text((70, 105), "250")
    doc.save(pdf_path)
    doc.close()

    candidate = find_chart_candidates(pdf_path)[0]
    clip = pymupdf.Rect(candidate.bbox)

    with pymupdf.open(str(pdf_path)) as document:
        text = document[0].get_text(clip=clip)
    assert "Q1" in text
    assert "250" in text


def test_label_margin_stays_on_page(tmp_path: Path) -> None:
    pdf_path = tmp_path / "edge.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(10, 10, 300, 300), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    doc.save(pdf_path)
    doc.close()

    candidate = find_chart_candidates(pdf_path)[0]

    assert candidate.bbox[0] == pytest.approx(0.0)
    assert candidate.bbox[1] == pytest.approx(0.0)


def test_ignores_small_logo(tmp_path: Path) -> None:
    pdf_path = tmp_path / "logo.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    _insert_image(page, pymupdf.Rect(72, 72, 132, 132))
    doc.save(pdf_path)
    doc.close()

    assert find_chart_candidates(pdf_path) == []


def test_text_only_pdf_has_no_candidates(tmp_path: Path) -> None:
    pdf_path = tmp_path / "text.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 72), "A report with only text and no charts.")
    doc.save(pdf_path)
    doc.close()

    assert find_chart_candidates(pdf_path) == []


def test_candidates_ordered_by_page_then_top(tmp_path: Path) -> None:
    pdf_path = tmp_path / "ordered.pdf"
    doc = pymupdf.open()
    first = doc.new_page(width=600, height=800)
    _insert_image(first, pymupdf.Rect(72, 72, 252, 192), color="red")
    _insert_image(first, pymupdf.Rect(300, 72, 480, 192), color="green")
    _insert_image(first, pymupdf.Rect(72, 420, 252, 540), color="blue")
    second = doc.new_page(width=600, height=800)
    _insert_image(second, pymupdf.Rect(72, 72, 252, 192), color="yellow")
    doc.save(pdf_path)
    doc.close()

    candidates = find_chart_candidates(pdf_path)

    assert [candidate.page for candidate in candidates] == [1, 1, 1, 2]
    assert [(round(c.bbox[1]), round(c.bbox[0])) for c in candidates] == [
        (72, 72),
        (72, 300),
        (420, 72),
        (72, 72),
    ]


def test_overlapping_image_and_vector_merge_into_one(tmp_path: Path) -> None:
    pdf_path = tmp_path / "merged.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    _insert_image(page, pymupdf.Rect(100, 100, 400, 300))
    page.draw_rect(pymupdf.Rect(96, 96, 404, 304), color=(0, 0, 0), width=2)
    doc.save(pdf_path)
    doc.close()

    candidates = find_chart_candidates(pdf_path)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.page == 1
    # The vector frame (96, 96, 404, 304) grows by the 36 pt label margin before merging.
    assert candidate.bbox == pytest.approx((60.0, 60.0, 440.0, 340.0))
    assert candidate.source == "image"
