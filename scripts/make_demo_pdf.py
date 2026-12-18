"""Build examples/demo.pdf: a short report mixing raster and vector charts.

Pages:
1. Two ChartQA test charts embedded as images, with short paragraphs (ChartQA is GPL-3.0;
   the attribution is printed on the page).
2. A vector bar chart drawn with PyMuPDF from made-up example data, with text axis labels,
   plus a small logo that the chart finder must ignore.

Usage: python scripts/make_demo_pdf.py   (needs the ChartQA table cache; it downloads it once)
"""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image

from chartreader.data import load_chartqa_tables

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "demo.pdf"
CHART_IDS = ("two_col_20669", "00339007006077")
ATTRIBUTION = (
    "Charts on this page: ChartQA test set (Masry et al., ACL Findings 2022), "
    "GPL-3.0, https://huggingface.co/datasets/ahmed-masry/ChartQA"
)
# Made-up example data for the vector chart (no third-party source).
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun")
SALES = (120, 135, 160, 150, 96, 90)


def _fit(image: Image.Image, box: pymupdf.Rect) -> pymupdf.Rect:
    """Return the largest rect inside `box` with the image's aspect ratio."""
    scale = min(box.width / image.width, box.height / image.height)
    width, height = image.width * scale, image.height * scale
    return pymupdf.Rect(box.x0, box.y0, box.x0 + width, box.y0 + height)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _raster_page(document: pymupdf.Document) -> None:
    examples = {example.id: example for example in load_chartqa_tables("test")}
    page = document.new_page(width=595, height=842)  # A4
    page.insert_text((56, 64), "Demo report: charts for blind readers", fontsize=18)
    page.insert_textbox(
        pymupdf.Rect(56, 80, 539, 120),
        "This page embeds two charts as images. The reader should find both, extract their "
        "data tables and write a short spoken summary for each.",
        fontsize=10,
    )
    top = 130.0
    for chart_id in CHART_IDS:
        image = examples[chart_id].image
        rect = _fit(image, pymupdf.Rect(56, top, 539, top + 300))
        page.insert_image(rect, stream=_png(image))
        top = rect.y1 + 30
    page.insert_textbox(pymupdf.Rect(56, 800, 539, 830), ATTRIBUTION, fontsize=7)


def _vector_page(document: pymupdf.Document) -> None:
    page = document.new_page(width=595, height=842)
    page.insert_text((56, 64), "Monthly sales (example data, units)", fontsize=14)

    logo = Image.new("RGB", (40, 40), (30, 90, 160))
    page.insert_image(pymupdf.Rect(500, 40, 540, 80), stream=_png(logo))

    left, bottom, top_y, right = 110.0, 460.0, 160.0, 500.0
    page.draw_line((left, top_y), (left, bottom), color=(0, 0, 0), width=1.5)
    page.draw_line((left, bottom), (right, bottom), color=(0, 0, 0), width=1.5)
    scale = (bottom - top_y) / 200.0
    for tick in range(0, 201, 50):
        y = bottom - tick * scale
        page.draw_line((left - 4, y), (left, y), color=(0, 0, 0), width=1)
        page.insert_text((left - 30, y + 3), str(tick), fontsize=8)
    slot = (right - left) / len(MONTHS)
    for index, (month, value) in enumerate(zip(MONTHS, SALES)):
        x0 = left + index * slot + slot * 0.2
        x1 = x0 + slot * 0.6
        page.draw_rect(
            pymupdf.Rect(x0, bottom - value * scale, x1, bottom),
            color=(0.1, 0.2, 0.4),
            fill=(0.25, 0.45, 0.8),
        )
        page.insert_text((x0 + 2, bottom - value * scale - 4), str(value), fontsize=8)
        page.insert_text((x0 + 4, bottom + 14), month, fontsize=9)
    page.insert_text((left, bottom + 34), "Month", fontsize=9)
    page.insert_textbox(
        pymupdf.Rect(56, 520, 539, 600),
        "This chart is drawn as vector graphics with text labels, the way most "
        "report generators export charts. The small square logo above must be ignored.",
        fontsize=10,
    )


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    _raster_page(document)
    _vector_page(document)
    document.save(OUT)
    document.close()
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
