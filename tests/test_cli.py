"""Tests for the command line interface (no network: the dataset loader is patched)."""

import json

from PIL import Image

import chartreader.cli
from chartreader.data import ChartQAExample


def test_cli_eval_fake(tmp_path, monkeypatch):
    image = Image.new("RGB", (4, 4))
    examples = [ChartQAExample(f"test-{i}", image, f"q{i}", "0") for i in range(5)]
    monkeypatch.setattr(chartreader.cli, "load_chartqa", lambda split: examples)

    code = chartreader.cli.main(["eval", "--model", "fake", "--n", "3", "--out", str(tmp_path)])

    assert code == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["n_scored"] == 3
    assert metrics["relaxed_accuracy"] == 1.0
