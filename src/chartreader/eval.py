"""Resumable ChartQA evaluation: one JSONL line per example, metrics computed from the file."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

from chartreader.data import ChartQAExample
from chartreader.metrics import relaxed_match
from chartreader.models.base import PROMPT_VERSION, ChartModel

PREDICTIONS = "predictions.jsonl"
RUN_CONFIG = "run_config.json"
METRICS = "metrics.json"


def git_commit() -> str:
    """Return the current git commit hash, or 'unknown' outside a repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _check_config(out_dir: Path, config: dict) -> None:
    """Write the run config on first start; refuse to mix runs with a different config."""
    path = out_dir / RUN_CONFIG
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError(
                f"{out_dir} holds a different run ({existing}); use a new --out folder."
            )
    else:
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _load_predictions(path: Path) -> dict[str, dict]:
    """Read saved predictions, dropping unparsable lines (e.g. a write cut off by a crash)."""
    records: dict[str, dict] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and "id" in record:
            records[record["id"]] = record
    return records


def _write_jsonl(path: Path, records: dict[str, dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records.values():
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_eval(
    model: ChartModel,
    examples: list[ChartQAExample],
    out_dir: Path,
    *,
    split: str,
    n: Optional[int],
    seed: int,
) -> dict:
    """Score `model` on `examples`, resuming from `out_dir`; return and save the metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_id": model.model_id,
        "adapter_id": model.adapter_id,
        "prompt_version": PROMPT_VERSION,
        "split": split,
        "n": n,
        "seed": seed,
    }
    _check_config(out_dir, config)

    predictions_path = out_dir / PREDICTIONS
    done = _load_predictions(predictions_path)
    _write_jsonl(predictions_path, done)  # rewrite without any truncated line

    with predictions_path.open("a", encoding="utf-8") as stream:
        for example in examples:
            if example.id in done:
                continue
            prediction = model.answer(example.image, example.question)
            record = {
                "id": example.id,
                "question": example.question,
                "answer": example.answer,
                "prediction": prediction,
                "correct": relaxed_match(prediction, example.answer),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()

    scored = _load_predictions(predictions_path)
    n_correct = sum(bool(record["correct"]) for record in scored.values())
    metrics = {
        **config,
        "git_commit": git_commit(),
        "relaxed_accuracy": n_correct / len(scored) if scored else 0.0,
        "n_scored": len(scored),
    }
    (out_dir / METRICS).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
