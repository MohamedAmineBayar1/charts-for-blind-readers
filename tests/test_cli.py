"""Tests for the command line interface (no network: the dataset loader is patched)."""

import io
import json

import pymupdf
from PIL import Image

import chartreader.cli
from chartreader.data import ChartQAExample, ChartTableExample
from chartreader.table import Table


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_cli_eval_fake(tmp_path, monkeypatch):
    image = Image.new("RGB", (4, 4))
    examples = [ChartQAExample(f"test-{i}", image, f"q{i}", "0") for i in range(5)]
    monkeypatch.setattr(chartreader.cli, "load_chartqa", lambda split: examples)

    code = chartreader.cli.main(["eval", "--model", "fake", "--n", "3", "--out", str(tmp_path)])

    assert code == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_scored"] == 3
    assert metrics["relaxed_accuracy"] == 1.0


def test_cli_eval_table_fake(tmp_path, monkeypatch):
    table = Table(("a", "b"), (("x", "1"),))
    examples = [ChartTableExample(f"chart-{i}", _png_bytes(), table) for i in range(2)]
    monkeypatch.setattr(chartreader.cli, "load_chartqa_tables", lambda split: examples)

    code = chartreader.cli.main(["eval-table", "--model", "fake", "--out", str(tmp_path)])

    assert code == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["task"] == "table"
    assert metrics["prompt_version"] == "table-v1"
    assert metrics["n_scored"] == 2
    assert metrics["rms_f1"] == 1.0


def test_cli_read_fake(tmp_path, capsys):
    pdf_path = tmp_path / "annual.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_line((100, 100), (100, 400), color=(0, 0, 0), width=2)
    page.draw_line((100, 400), (500, 400), color=(0, 0, 0), width=2)
    page.draw_rect(
        pymupdf.Rect(130, 300, 180, 400),
        color=(0, 0, 0),
        fill=(0.2, 0.4, 0.8),
    )
    doc.save(pdf_path)
    doc.close()
    out = tmp_path / "out" / "report.html"

    code = chartreader.cli.main(["read", str(pdf_path), "--model", "fake", "--out", str(out)])

    assert code == 0
    assert out.exists()
    text_path = out.with_suffix(".txt")
    assert text_path.exists()
    html = out.read_text(encoding="utf-8")
    assert "<title>annual</title>" in html
    assert "<h1>annual</h1>" in html
    assert "Chart 1 (page 1)" in html
    text = text_path.read_text(encoding="utf-8")
    assert "Chart 1 (page 1)" in text
    assert "a: x; b: 1" in text
    assert "1" in capsys.readouterr().out


def test_cli_read_passes_adapter_id(tmp_path, monkeypatch):
    seen = {}

    def fake_get_model(name, **kwargs):
        seen.update(kwargs)
        return chartreader.models.get_model("fake")

    monkeypatch.setattr(chartreader.cli, "get_model", fake_get_model)
    pdf_path = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()

    code = chartreader.cli.main(
        ["read", str(pdf_path), "--model", "hf", "--adapter-id", "/adapters/x/adapter",
         "--out", str(tmp_path / "r.html")]
    )

    assert code == 0
    assert seen == {"adapter_id": "/adapters/x/adapter"}
