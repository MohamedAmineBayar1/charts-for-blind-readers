"""Render a Markdown summary from evaluation metrics files."""

import json
import sys
from pathlib import Path


def build_table(results_dir: Path) -> str:
    """Build a sorted Markdown table from run metrics JSON files."""
    rows = []
    for path in results_dir.glob("*/metrics.json"):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        rows.append(metrics)
    rows.sort(key=lambda row: (row["model_id"], row["adapter_id"] or ""))
    lines = ["| Model | Adapter | Prompt | Split | N | Relaxed acc. (%) | Commit |",
             "| --- | --- | --- | --- | ---: | ---: | --- |"]
    for row in rows:
        lines.append(f"| {row['model_id']} | {row['adapter_id'] or ''} | {row['prompt_version']} | "
                     f"{row['split']} | {row['n_scored']} | {row['relaxed_accuracy'] * 100:.1f} | "
                     f"{row['git_commit'][:7]} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(build_table(Path(sys.argv[1])))
