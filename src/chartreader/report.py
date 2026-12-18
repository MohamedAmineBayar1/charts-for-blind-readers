"""Accessible HTML and plain-text reports for charts read from a PDF."""

from __future__ import annotations

import base64
import html
import io

from PIL import Image

from chartreader.reader import ChartResult
from chartreader.table import Table

NO_TABLE_TEXT = "The data table could not be extracted."
NO_CHARTS_TEXT = "No charts found."

_STYLE = """
body { max-width: 46rem; margin: 1rem auto; padding: 0 1rem; color: #111; background: #fff;
       font-family: Georgia, "Times New Roman", serif; line-height: 1.6; }
h1, h2, caption, th { font-family: Arial, Helvetica, sans-serif; }
img { max-width: 100%; height: auto; }
table { border-collapse: collapse; margin: 1rem 0; }
caption { text-align: left; font-weight: bold; padding-bottom: 0.4rem; }
th, td { border: 1px solid #444; padding: 0.35rem 0.6rem; text-align: left; }
thead th { background: #eee; }
""".strip()


def _escape(text: str) -> str:
    """Escape a string for use as HTML text or an attribute value."""
    return html.escape(text)


def _image_data_uri(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data URI."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _table_lines(table: Table, index: int, page: int) -> list[str]:
    """Render the data table for chart `index` as accessible HTML lines."""
    lines = [
        "<table>",
        f"<caption>Data for chart {index}, page {page}</caption>",
        "<thead>",
        "<tr>",
    ]
    for cell in table.header:
        lines.append(f'<th scope="col">{_escape(cell)}</th>')
    lines.extend(["</tr>", "</thead>", "<tbody>"])
    for row in table.rows:
        lines.append("<tr>")
        for position, cell in enumerate(row):
            if position == 0:
                lines.append(f'<th scope="row">{_escape(cell)}</th>')
            else:
                lines.append(f"<td>{_escape(cell)}</td>")
        lines.append("</tr>")
    lines.extend(["</tbody>", "</table>"])
    return lines


def _section_lines(result: ChartResult) -> list[str]:
    """Render one chart result as an HTML section."""
    heading = f"Chart {result.index} (page {result.page})"
    summary = _escape(result.summary)
    lines = [
        f'<section aria-labelledby="chart-{result.index}-heading">',
        f'<h2 id="chart-{result.index}-heading">{heading}</h2>',
        f"<p>{summary}</p>",
        # Short alt: the summary is in the paragraph above, so repeating it would make
        # screen readers read it twice.
        f'<img src="{_image_data_uri(result.image)}" '
        f'alt="Chart {result.index}. Its summary and data table are in the text.">',
    ]
    if result.table is None:
        lines.append(f"<p>{NO_TABLE_TEXT}</p>")
    else:
        lines.extend(_table_lines(result.table, result.index, result.page))
    lines.append("</section>")
    return lines


def render_report(results: list[ChartResult], title: str) -> str:
    """Render chart results as a self-contained, JavaScript-free HTML5 report."""
    lines = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_escape(title)}</title>",
        "<style>",
        _STYLE,
        "</style>",
        "</head>",
        "<body>",
        "<main>",
        f"<h1>{_escape(title)}</h1>",
    ]
    if not results:
        lines.append(f"<p>{NO_CHARTS_TEXT}</p>")
    for result in results:
        lines.extend(_section_lines(result))
    lines.extend(["</main>", "</body>", "</html>"])
    return "\n".join(lines) + "\n"


def render_text(results: list[ChartResult]) -> str:
    """Render chart results as plain text with one 'Header: value' line per data row."""
    if not results:
        return NO_CHARTS_TEXT + "\n"
    blocks: list[str] = []
    for result in results:
        lines = [
            f"Chart {result.index} (page {result.page})",
            "",
            result.summary,
            "",
        ]
        if result.table is None:
            lines.append(NO_TABLE_TEXT)
        else:
            for row in result.table.rows:
                cells = [
                    f"{header}: {value}"
                    for header, value in zip(result.table.header, row)
                ]
                lines.append("; ".join(cells))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"
