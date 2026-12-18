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


def _write_table_metrics(folder: Path, model_id: str, f1: float) -> None:
    folder.mkdir()
    metrics = {
        "model_id": model_id,
        "adapter_id": None,
        "prompt_version": "table-v1",
        "split": "test",
        "n": 300,
        "seed": 0,
        "git_commit": "0123456789abcdef",
        "task": "table",
        "rms_precision": 0.4,
        "rms_recall": 0.6,
        "rms_f1": f1,
        "n_scored": 300,
    }
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


def test_build_table_has_both_sections(tmp_path):
    _write_metrics(tmp_path / "qa", "model-a", 1.0)  # no task key: counts as qa
    _write_table_metrics(tmp_path / "table", "model-b", 0.5)

    lines = results_table.build_table(tmp_path).splitlines()

    assert "| Relaxed acc. (%) |" in lines[0]
    assert lines[2] == "| model-a |  | qa-v1 | test | 3 | 100.0 | 0123456 |"
    assert "**Chart-to-table (RMS-F1 %)**" in lines
    assert "| Precision | Recall | F1 | F1, % ignored |" in lines[-3]
    # No percent-insensitive score saved for this run: shown as "n/a", never invented.
    assert lines[-1] == (
        "| model-b |  | table-v1 | test | 300 | 40.0 | 60.0 | 50.0 | n/a | 0123456 |"
    )


def test_build_table_shows_percent_insensitive_f1(tmp_path):
    _write_table_metrics(tmp_path / "table", "model-b", 0.5)
    path = tmp_path / "table" / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metrics["rms_f1_pct_insensitive"] = 0.55
    path.write_text(json.dumps(metrics), encoding="utf-8")

    lines = results_table.build_table(tmp_path).splitlines()

    assert lines[-1] == (
        "| model-b |  | table-v1 | test | 300 | 40.0 | 60.0 | 50.0 | 55.0 | 0123456 |"
    )
