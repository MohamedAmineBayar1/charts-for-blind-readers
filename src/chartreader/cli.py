"""Command line interface: `chartreader eval ...` and `chartreader eval-table ...`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from chartreader.data import load_chartqa, load_chartqa_tables, sample
from chartreader.eval import run_eval, run_table_eval
from chartreader.models import get_model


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
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Run the requested command and return a process exit code."""
    args = _build_parser().parse_args(argv)

    model_kwargs = {}
    if args.model_id:
        model_kwargs["model_id"] = args.model_id
    if args.adapter_id:
        model_kwargs["adapter_id"] = args.adapter_id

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
