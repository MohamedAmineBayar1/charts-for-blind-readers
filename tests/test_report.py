"""Tests for the accessible HTML report and the plain-text report."""

import base64
from html.parser import HTMLParser

from PIL import Image

from chartreader.reader import ChartResult
from chartreader.report import render_report, render_text
from chartreader.table import Table


class _Collector(HTMLParser):
    """Collect tags, attributes and text from a report for structural assertions."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []
        self.declarations: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    def handle_decl(self, decl: str) -> None:
        self.declarations.append(decl)

    def with_tag(self, tag: str) -> list[dict[str, str | None]]:
        return [attrs for name, attrs in self.tags if name == tag]


def _result(
    index: int = 1,
    page: int = 2,
    table: Table | None = None,
    summary: str = "Sales rose to 10 in March.",
) -> ChartResult:
    if table is None:
        table = Table(("Month", "Sales"), (("Jan", "4"), ("Mar", "10")))
    image = Image.new("RGB", (8, 8), "white")
    return ChartResult(index, page, image, table, summary)


def _parse(html: str) -> _Collector:
    collector = _Collector()
    collector.feed(html)
    collector.close()
    return collector


def test_report_accessibility_structure() -> None:
    summary = "Sales rose to 10 in March."
    html = render_report([_result(summary=summary)], "Annual report")

    collector = _parse(html)

    assert "doctype html" in [decl.lower() for decl in collector.declarations]
    assert collector.with_tag("html")[0]["lang"] == "en"
    assert collector.with_tag("meta")[0]["charset"] == "utf-8"
    assert len(collector.with_tag("h1")) == 1
    title_text = "".join(collector.text)
    assert "Annual report" in title_text
    sections = collector.with_tag("section")
    assert len(sections) == 1
    assert sections[0]["aria-labelledby"] == "chart-1-heading"
    headings = collector.with_tag("h2")
    assert len(headings) == 1
    assert headings[0]["id"] == "chart-1-heading"
    assert "Chart 1 (page 2)" in title_text
    assert summary in title_text
    images = collector.with_tag("img")
    assert len(images) == 1
    source = images[0]["src"]
    assert source.startswith("data:image/png;base64,")
    decoded = base64.b64decode(source.split(",", 1)[1])
    assert decoded.startswith(b"\x89PNG")
    # The summary is already in the <p> above; the alt text must not make screen readers repeat it.
    assert images[0]["alt"] == "Chart 1. Its summary and data table are in the text."
    captions = collector.with_tag("caption")
    assert len(captions) == 1
    assert "Data for chart 1, page 2" in title_text
    col_headers = [
        attrs for attrs in collector.with_tag("th") if attrs.get("scope") == "col"
    ]
    row_headers = [
        attrs for attrs in collector.with_tag("th") if attrs.get("scope") == "row"
    ]
    assert len(col_headers) == 2
    assert len(row_headers) == 2
    assert [attrs for attrs in collector.with_tag("th") if not attrs.get("scope")] == []
    assert collector.with_tag("script") == []
    assert "http://" not in html
    assert "https://" not in html


def test_report_multiple_charts_numbered() -> None:
    html = render_report([_result(1, 2), _result(2, 5)], "Report")

    collector = _parse(html)

    assert len(collector.with_tag("section")) == 2
    assert [attrs["id"] for attrs in collector.with_tag("h2")] == [
        "chart-1-heading",
        "chart-2-heading",
    ]
    assert len(collector.with_tag("table")) == 2
    assert len(collector.with_tag("h1")) == 1


def test_report_without_table_message() -> None:
    image = Image.new("RGB", (8, 8), "white")
    result = ChartResult(1, 2, image, None, "A summary.")

    html = render_report([result], "Report")

    assert "The data table could not be extracted." in html
    assert "A summary." in html
    assert "<table>" not in html


def test_report_no_charts_message() -> None:
    html = render_report([], "Empty report")

    collector = _parse(html)

    assert "<p>No charts found.</p>" in html
    assert len(collector.with_tag("h1")) == 1
    assert "Empty report" in "".join(collector.text)
    assert collector.with_tag("section") == []


def test_report_escapes_model_strings() -> None:
    summary = "<script>alert(1)</script>"
    table = Table(("A<B>", "C&D"), (("<b>x</b>", '"1"'),))
    result = ChartResult(1, 1, Image.new("RGB", (4, 4)), table, summary)

    html = render_report([result], "Report <1> & notes")

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<b>" not in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html
    assert "A&lt;B&gt;" in html
    assert "C&amp;D" in html
    assert "&quot;1&quot;" in html
    assert "Report &lt;1&gt; &amp; notes" in html
    assert html.count("&lt;script&gt;alert(1)&lt;/script&gt;") == 1  # in the <p> only


def test_render_text_reads_rows() -> None:
    table = Table(("Month", "Sales"), (("Jan", "4"), ("Mar", "10")))
    results = [_result(index=1, page=3, table=table, summary="Sales rose.")]

    text = render_text(results)

    assert text == (
        "Chart 1 (page 3)\n"
        "\n"
        "Sales rose.\n"
        "\n"
        "Month: Jan; Sales: 4\n"
        "Month: Mar; Sales: 10\n"
    )


def test_render_text_without_table_and_empty() -> None:
    image = Image.new("RGB", (4, 4))
    result = ChartResult(1, 1, image, None, "A summary.")

    text = render_text([result])

    assert "The data table could not be extracted." in text
    assert render_text([]) == "No charts found.\n"
