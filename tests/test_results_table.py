"""Tests for the README results table builder."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "results_table.py"
_spec = importlib.util.spec_from_file_location("results_table", SCRIPT)
results_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(results_table)


def _write_metrics(folder: Path, model_id: str, accuracy: float) -> None:
    folder.mkdir()
    metrics = {
        "model_id": model_id,
        "adapter_id": None,
        "prompt_version": "qa-v1",
        "split": "test",
        "n": 3,
        "seed": 0,
        "git_commit": "0123456789abcdef",
        "relaxed_accuracy": accuracy,
        "n_scored": 3,
    }
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_build_table(tmp_path):
    _write_metrics(tmp_path / "b", "model-b", 2 / 3)
    _write_metrics(tmp_path / "a", "model-a", 1.0)

    lines = results_table.build_table(tmp_path).splitlines()

    assert len(lines) == 4  # header, separator, 2 rows
    assert lines[2].startswith("| model-a |")
    assert "| 66.7 |" in lines[3]
    assert "| 0123456 |" in lines[3]
