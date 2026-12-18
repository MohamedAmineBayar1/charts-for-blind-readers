"""Command line interface: `chartreader eval`, `eval-table`, `read` and `train`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from chartreader import train as training
from chartreader.data import load_chartqa, load_chartqa_tables, sample
from chartreader.eval import rescore_table_run, run_eval, run_table_eval
from chartreader.models import get_model
from chartreader.reader import read_pdf
from chartreader.report import render_report, render_text


def _add_eval_arguments(command: argparse.ArgumentParser, default_n: int) -> None:
    """Add the model, split, subset and output options shared by the eval commands."""
    command.add_argument("--model", choices=("fake", "hf"), required=True)
    command.add_argument("--model-id", help="Hugging Face model id (hf backend).")
    command.add_argument("--adapter-id", help="LoRA adapter id (hf backend).")
    command.add_argument("--split", default="test")
    command.add_argument("--n", type=int, default=default_n, help="Subset size; 0 = full split.")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--out", required=True, help="Run folder, e.g. results/<run_id>.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chartreader")
    commands = parser.add_subparsers(dest="command", required=True)

    eval_cmd = commands.add_parser("eval", help="Score a model on ChartQA (relaxed accuracy).")
    _add_eval_arguments(eval_cmd, default_n=500)
    table_cmd = commands.add_parser(
        "eval-table", help="Score chart-to-table extraction on ChartQA (RMS-F1)."
    )
    _add_eval_arguments(table_cmd, default_n=300)
    read_cmd = commands.add_parser(
        "read", help="Read the charts in a PDF into an accessible HTML report."
    )
    read_cmd.add_argument("pdf", type=Path, help="Input PDF file.")
    read_cmd.add_argument("--model", choices=("fake", "hf"), required=True)
    read_cmd.add_argument("--model-id", help="Hugging Face model id (hf backend).")
    read_cmd.add_argument("--adapter-id", help="LoRA adapter id (hf backend).")
    read_cmd.add_argument("--out", required=True, help="HTML report path, e.g. report.html.")
    rescore_cmd = commands.add_parser(
        "rescore-table", help="Recompute the scores of a saved table run (no model needed)."
    )
    rescore_cmd.add_argument("run_dir", type=Path, help="Run folder, e.g. results/<run_id>.")
    train_cmd = commands.add_parser(
        "train", help="Fine-tune Qwen3-VL with LoRA on ChartQA train (needs the hf extra)."
    )
    _add_train_arguments(train_cmd)
    return parser


def _add_train_arguments(command: argparse.ArgumentParser) -> None:
    """Add the data, schedule and output options of the train command."""
    defaults = training.TrainConfig()
    command.add_argument("--out", required=True, help="Run folder, e.g. runs/lora.")
    command.add_argument(
        "--n-table", type=int, default=defaults.n_table, help="Table training examples."
    )
    command.add_argument(
        "--n-qa", type=int, default=defaults.n_qa, help="QA training examples."
    )
    command.add_argument(
        "--n-val-table",
        type=int,
        default=defaults.n_val_table,
        help="Table validation examples.",
    )
    command.add_argument(
        "--n-val-qa", type=int, default=defaults.n_val_qa, help="QA validation examples."
    )
    command.add_argument(
        "--max-steps",
        type=int,
        default=defaults.max_steps,
        help="Optimiser steps; 0 = one epoch.",
    )
    command.add_argument(
        "--eval-steps", type=int, default=defaults.eval_steps, help="Evaluate every N steps."
    )
    command.add_argument(
        "--save-steps", type=int, default=defaults.save_steps, help="Checkpoint every N steps."
    )
    command.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the last checkpoint in the output folder.",
    )


def _run_train(args: argparse.Namespace) -> int:
    """Run LoRA training, or explain how to install the hf extra."""
    if not training.hf_dependencies_available():
        print(
            f"The train command needs the hf extra: {training.HF_EXTRA_HINT}",
            file=sys.stderr,
        )
        return 2
    config = training.TrainConfig(
        output_dir=args.out,
        n_table=args.n_table,
        n_qa=args.n_qa,
        n_val_table=args.n_val_table,
        n_val_qa=args.n_val_qa,
        max_steps=args.max_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
    )
    adapter_path = training.train_lora(config, resume=args.resume)
    print(f"Adapter saved to {adapter_path}")
    return 0


def _run_read(args: argparse.Namespace, model_kwargs: dict) -> int:
    """Read a PDF, write its HTML and text reports and print the chart count."""
    model = get_model(args.model, **model_kwargs)
    results = read_pdf(args.pdf, model)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_report(results, args.pdf.stem), encoding="utf-8", newline="\n"
    )
    out_path.with_suffix(".txt").write_text(
        render_text(results), encoding="utf-8", newline="\n"
    )
    print(f"Found {len(results)} chart(s).")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Run the requested command and return a process exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "rescore-table":
        print(json.dumps(rescore_table_run(args.run_dir), indent=2))
        return 0
    if args.command == "train":
        return _run_train(args)

    model_kwargs = {}
    if args.model_id:
        model_kwargs["model_id"] = args.model_id
    if args.adapter_id:
        model_kwargs["adapter_id"] = args.adapter_id
    if args.command == "read":
        return _run_read(args, model_kwargs)

    n = None if args.n == 0 else args.n
    is_table = args.command == "eval-table"
    loader = load_chartqa_tables if is_table else load_chartqa
    runner = run_table_eval if is_table else run_eval
    examples = sample(loader(args.split), n, args.seed)
    model = get_model(args.model, **model_kwargs)
    metrics = runner(model, examples, Path(args.out), split=args.split, n=n, seed=args.seed)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
