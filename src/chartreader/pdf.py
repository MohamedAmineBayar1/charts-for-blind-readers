"""Find chart candidates in PDF files and render them as images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class ChartCandidate:
    """One chart-sized region of a PDF page, rendered to an RGB image.

    `page` is 1-based and `source` is "image" for an embedded raster image or
    "vector" for a cluster of vector drawings (or "image" when a merged region
    contains both).
    """

    page: int
    bbox: BBox
    image: Image.Image
    source: str


def _rect_bbox(rect: pymupdf.Rect) -> BBox:
    """Convert a PyMuPDF rectangle to a plain (x0, y0, x1, y1) tuple."""
    return (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))


def _area(bbox: BBox) -> float:
    """Return the area of a bounding box."""
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _intersection_area(first: BBox, second: BBox) -> float:
    """Return the area shared by two bounding boxes."""
    width = min(first[2], second[2]) - max(first[0], second[0])
    height = min(first[3], second[3]) - max(first[1], second[1])
    return max(0.0, width) * max(0.0, height)


def _mostly_overlaps(first: BBox, second: BBox) -> bool:
    """Return whether two boxes overlap by more than half the smaller's area."""
    smaller = min(_area(first), _area(second))
    return smaller > 0.0 and _intersection_area(first, second) > 0.5 * smaller


def _union(first: BBox, second: BBox) -> BBox:
    """Return the smallest box containing both boxes."""
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def _grow(bbox: BBox, margin: float, page_box: BBox) -> BBox:
    """Grow `bbox` by `margin` on every side, staying inside `page_box`."""
    return (
        max(page_box[0], bbox[0] - margin),
        max(page_box[1], bbox[1] - margin),
        min(page_box[2], bbox[2] + margin),
        min(page_box[3], bbox[3] + margin),
    )


def _raw_boxes(
    page: pymupdf.Page, min_size: float, label_margin: float
) -> list[tuple[BBox, str]]:
    """Return chart-sized embedded image and vector drawing boxes on a page.

    An embedded image is a chart candidate when its placed box is at least
    `min_size` PDF points on both sides; vector drawings come pre-clustered
    by PyMuPDF (`page.cluster_drawings`) and are filtered by the same size.
    Vector boxes then grow by `label_margin`: axis labels, tick values and
    legends are text, not drawings, and the model needs them to read the data.
    """
    boxes: list[tuple[BBox, str]] = []
    for info in page.get_image_info():
        bbox = tuple(float(value) for value in info["bbox"])
        boxes.append((bbox, "image"))
    for rect in page.cluster_drawings():
        boxes.append((_rect_bbox(rect), "vector"))

    page_box = _rect_bbox(page.rect)
    kept: list[tuple[BBox, str]] = []
    for bbox, source in boxes:
        if bbox[2] - bbox[0] < min_size or bbox[3] - bbox[1] < min_size:
            continue
        if source == "vector":
            bbox = _grow(bbox, label_margin, page_box)
        kept.append((bbox, source))
    return kept


def _merge_boxes(boxes: list[tuple[BBox, str]]) -> list[tuple[BBox, str]]:
    """Merge boxes overlapping by more than half the smaller box's area.

    Merging repeats until no pair overlaps, so a grown union can absorb a
    further box. A merged box keeps source "image" if any part was an image,
    since the embedded picture is the chart itself and vector marks around it
    are usually a frame or annotation.
    """
    merged = True
    while merged:
        merged = False
        result: list[tuple[BBox, str]] = []
        remaining = list(boxes)
        while remaining:
            bbox, source = remaining.pop(0)
            index = 0
            while index < len(remaining):
                other_bbox, other_source = remaining[index]
                if _mostly_overlaps(bbox, other_bbox):
                    bbox = _union(bbox, other_bbox)
                    if "image" in (source, other_source):
                        source = "image"
                    remaining.pop(index)
                    merged = True
                else:
                    index += 1
            result.append((bbox, source))
        boxes = result
    return boxes


def _render(page: pymupdf.Page, bbox: BBox, dpi: int) -> Image.Image:
    """Render the page region `bbox` at `dpi` as an RGB PIL image."""
    pixmap = page.get_pixmap(clip=pymupdf.Rect(bbox), dpi=dpi, alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def find_chart_candidates(
    pdf_path: Path,
    min_size: float = 120.0,
    dpi: int = 144,
    label_margin: float = 36.0,
) -> list[ChartCandidate]:
    """Find chart-sized regions in a PDF, ordered by page then top-to-bottom.

    Embedded images and clusters of vector drawings are candidates when both
    sides of their bounding box are at least `min_size` PDF points. Vector
    boxes grow by `label_margin` points (half an inch) so text labels stay in.
    Boxes overlapping by more than 50% of the smaller box's area are merged
    into one candidate, then each candidate is rendered at `dpi` dots per inch.
    Ordering is by 1-based page, then top edge and left edge.
    """
    candidates: list[ChartCandidate] = []
    with pymupdf.open(str(pdf_path)) as document:
        for page_number, page in enumerate(document, start=1):
            boxes = _merge_boxes(_raw_boxes(page, min_size, label_margin))
            boxes.sort(key=lambda item: (item[0][1], item[0][0], item[0][3], item[0][2]))
            for bbox, source in boxes:
                candidates.append(
                    ChartCandidate(page_number, bbox, _render(page, bbox, dpi), source)
                )
    return candidates
