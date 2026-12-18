"""Resumable ChartQA evaluation: one JSONL line per example, metrics computed from the file."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from chartreader.data import ChartQAExample, ChartTableExample
from chartreader.metrics import relaxed_match
from chartreader.models.base import PROMPT_VERSION, TABLE_PROMPT_VERSION, ChartModel
from chartreader.table import Table, parse_table
from chartreader.table_metrics import mean_rms, rms_scores

PREDICTIONS = "predictions.jsonl"
RUN_CONFIG = "run_config.json"
METRICS = "metrics.json"
QA = "qa"
TABLE = "table"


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
        existing.setdefault("task", QA)  # run folders written before tasks were recorded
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


def _run_config(
    model: ChartModel,
    prompt_version: str,
    task: str,
    split: str,
    n: Optional[int],
    seed: int,
) -> dict:
    """Return the run settings stored in run_config.json and metrics.json."""
    return {
        "model_id": model.model_id,
        "adapter_id": model.adapter_id,
        "prompt_version": prompt_version,
        "split": split,
        "n": n,
        "seed": seed,
        "task": task,
    }


def _prepare_run(out_dir: Path, config: dict) -> tuple[Path, dict[str, dict]]:
    """Check the run folder, drop any truncated line and return the saved records."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_config(out_dir, config)
    predictions_path = out_dir / PREDICTIONS
    done = _load_predictions(predictions_path)
    _write_jsonl(predictions_path, done)  # rewrite without any truncated line
    return predictions_path, done


def _run_pending(
    predictions_path: Path,
    examples: Iterable[Any],
    done: dict[str, dict],
    record_for: Callable[[Any], dict],
) -> None:
    """Score each example not yet in `done`, appending every record and flushing it."""
    with predictions_path.open("a", encoding="utf-8") as stream:
        for example in examples:
            if example.id in done:
                continue
            stream.write(json.dumps(record_for(example), ensure_ascii=False) + "\n")
            stream.flush()


def _save_metrics(out_dir: Path, config: dict, values: dict) -> dict:
    """Write metrics.json from the run config, git commit and computed values."""
    metrics = {**config, "git_commit": git_commit(), **values}
    (out_dir / METRICS).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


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
    config = _run_config(model, PROMPT_VERSION, QA, split, n, seed)
    predictions_path, done = _prepare_run(out_dir, config)

    def record_for(example: ChartQAExample) -> dict:
        prediction = model.answer(example.image, example.question)
        return {
            "id": example.id,
            "question": example.question,
            "answer": example.answer,
            "prediction": prediction,
            "correct": relaxed_match(prediction, example.answer),
        }

    _run_pending(predictions_path, examples, done, record_for)

    scored = _load_predictions(predictions_path)
    n_correct = sum(bool(record["correct"]) for record in scored.values())
    return _save_metrics(
        out_dir,
        config,
        {
            "relaxed_accuracy": n_correct / len(scored) if scored else 0.0,
            "n_scored": len(scored),
        },
    )


def run_table_eval(
    model: ChartModel,
    examples: list[ChartTableExample],
    out_dir: Path,
    *,
    split: str,
    n: Optional[int],
    seed: int,
) -> dict:
    """Score chart-to-table extraction with RMS-F1, resuming from `out_dir`."""
    config = _run_config(model, TABLE_PROMPT_VERSION, TABLE, split, n, seed)
    predictions_path, done = _prepare_run(out_dir, config)

    def record_for(example: ChartTableExample) -> dict:
        prediction = model.to_table(example.image)
        return {
            "id": example.id,
            "prediction": prediction,
            "target": example.table.to_markdown(),
            **_table_line_scores(prediction, example.table),
        }

    _run_pending(predictions_path, examples, done, record_for)

    scored = _load_predictions(predictions_path)
    return _save_metrics(out_dir, config, _table_run_metrics(scored.values()))


def _table_line_scores(prediction: str, target: Table) -> dict[str, float]:
    """Per-chart scores: reference RMS precision/recall/F1 and the percent-insensitive F1."""
    predicted = parse_table(prediction) or Table((), ())
    strict = rms_scores(predicted, target)
    loose = rms_scores(predicted, target, ignore_percent=True)
    return {
        "precision": strict["precision"],
        "recall": strict["recall"],
        "f1": strict["f1"],
        "f1_pct_insensitive": loose["f1"],
    }


def _table_run_metrics(records: Iterable[dict]) -> dict:
    """Average the per-chart scores of a table run into its metrics values."""
    records = list(records)
    averages = mean_rms(records)
    loose = [record["f1_pct_insensitive"] for record in records]
    return {
        "rms_precision": averages["precision"],
        "rms_recall": averages["recall"],
        "rms_f1": averages["f1"],
        "rms_f1_pct_insensitive": sum(loose) / len(loose) if loose else 0.0,
        "n_scored": len(records),
    }


def rescore_table_run(out_dir: Path) -> dict:
    """Recompute every score of a saved table run from its predictions; no model needed.

    Rewrites predictions.jsonl and metrics.json. `git_commit` keeps the commit that produced
    the predictions; `rescored_commit` records the code that computed the scores.
    """
    config = json.loads((out_dir / RUN_CONFIG).read_text(encoding="utf-8"))
    if config.get("task") != TABLE:
        raise ValueError(f"{out_dir} is not a table run")
    predictions_path = out_dir / PREDICTIONS
    records = _load_predictions(predictions_path)
    for record in records.values():
        target = parse_table(record["target"]) or Table((), ())
        record.update(_table_line_scores(record["prediction"], target))
    _write_jsonl(predictions_path, records)

    old_metrics = json.loads((out_dir / METRICS).read_text(encoding="utf-8"))
    metrics = {
        **config,
        "git_commit": old_metrics["git_commit"],
        "rescored_commit": git_commit(),
        **_table_run_metrics(records.values()),
    }
    (out_dir / METRICS).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
