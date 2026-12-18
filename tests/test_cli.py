"""Tests for the command line interface (no network: the dataset loader is patched)."""

import io
import json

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
