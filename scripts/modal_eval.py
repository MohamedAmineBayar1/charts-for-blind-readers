"""Run `chartreader eval`, `eval-table` or `read` on a Modal cloud GPU and copy the output back.

Usage (needs the Modal CLI and a Modal token; Modal is not a project dependency):

    modal run --detach scripts/modal_eval.py --run-id qwen3vl2b-zeroshot-500 --n 500
    modal run --detach scripts/modal_eval.py --run-id qwen3vl2b-zeroshot-full --n 0
    modal run --detach scripts/modal_eval.py --run-id qwen3vl2b-zeroshot-table300 --task table --n 300
    modal run scripts/modal_eval.py --task read --pdf examples/demo.pdf

With a LoRA adapter trained by scripts/modal_train.py (read from the chartreader-adapters volume):

    modal run --detach scripts/modal_eval.py --run-id qwen3vl2b-lora-v1-full --n 0 --adapter lora-v1
    modal run scripts/modal_eval.py --task read --pdf examples/demo.pdf --adapter lora-v1

`--task read` writes <pdf stem>-report.html and .txt next to the input PDF.

With --detach the GPU job keeps running if the local command stops; fetch the run folder with
`modal volume get chartreader-runs <run-id> results/`.

The GPU worker clones the public repo at the given commit (default: origin/main), so the
`git_commit` recorded in metrics.json always points at public code. Runs resume: the run folder
lives on a Modal volume, so a re-run with the same --run-id skips answered questions.
"""

from __future__ import annotations

import pathlib

import modal

REPO_URL = "https://github.com/MohamedAmineBayar1/charts-for-blind-readers.git"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch", "torchvision", "transformers>=4.57", "accelerate", "peft", "datasets", "pillow",
        "scipy", "pymupdf",
    )
)
runs = modal.Volume.from_name("chartreader-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("chartreader-hf-cache", create_if_missing=True)
adapters = modal.Volume.from_name("chartreader-adapters", create_if_missing=True)
app = modal.App("chartreader-eval", image=image)


@app.function(
    # L4 runs bf16 natively; on a T4 (no bf16) Qwen3-VL-2B took ~17 s per question.
    # A10G (bf16) only when no L4 is free; the run folder's gpu.txt records the GPU used.
    gpu=["L4", "A10G"],
    timeout=4 * 60 * 60,
    volumes={"/runs": runs, "/root/.cache/huggingface": hf_cache, "/adapters": adapters},
)
def evaluate(
    run_id: str, n: int, seed: int, commit: str, task: str = "qa", adapter: str = ""
) -> dict[str, str]:
    """Clone the repo at `commit`, run the eval into /runs/<run_id>, return its files."""
    if task not in ("qa", "table"):
        raise ValueError(f"Unknown task: {task!r} (expected 'qa' or 'table')")
    _install_repo(commit)

    out_dir = f"/runs/{run_id}"
    import subprocess

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{out_dir}/gpu.txt", "a", encoding="utf-8") as stream:
        stream.write(gpu + "\n")  # one line per (re)start
    command = "eval-table" if task == "table" else "eval"
    try:
        _run(
            "chartreader", command, "--model", "hf", "--n", str(n), "--seed", str(seed),
            "--out", out_dir, *_adapter_args(adapter), cwd="/repo",
        )
    finally:
        runs.commit()
        hf_cache.commit()

    folder = pathlib.Path(out_dir)
    return {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}


def _run(*cmd: str, cwd: str | None = None) -> None:
    """Run a command in the GPU container, echoing it; raise if it fails."""
    import subprocess

    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def _adapter_args(adapter: str) -> list[str]:
    """CLI options loading /adapters/<adapter>/adapter, or none for the base model."""
    if not adapter:
        return []
    path = f"/adapters/{adapter}/adapter"
    if not pathlib.Path(path, "adapter_config.json").exists():
        raise FileNotFoundError(f"No adapter at {path} on the chartreader-adapters volume")
    return ["--adapter-id", path]


def _install_repo(commit: str) -> None:
    """Clone the public repo at `commit` into /repo and install the package."""
    _run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv")
    _run("git", "clone", "-q", REPO_URL, "/repo")
    _run("git", "checkout", "-q", commit, cwd="/repo")
    _run("git", "log", "--oneline", "-1", cwd="/repo")
    _run("pip", "install", "-q", "--no-deps", "-e", "/repo")


@app.function(
    gpu=["L4", "A10G"], timeout=60 * 60, volumes={"/root/.cache/huggingface": hf_cache, "/adapters": adapters}
)
def read(pdf_bytes: bytes, commit: str, adapter: str = "") -> dict[str, str]:
    """Run `chartreader read` on the given PDF; return the HTML and text reports."""
    _install_repo(commit)
    pdf = pathlib.Path("/tmp/input.pdf")
    pdf.write_bytes(pdf_bytes)
    try:
        _run(
            "chartreader", "read", str(pdf), "--model", "hf", "--out", "/tmp/report.html",
            *_adapter_args(adapter),
        )
    finally:
        hf_cache.commit()
    return {
        "html": pathlib.Path("/tmp/report.html").read_text(encoding="utf-8"),
        "txt": pathlib.Path("/tmp/report.txt").read_text(encoding="utf-8"),
    }


@app.local_entrypoint()
def main(
    run_id: str = "",
    n: int = 500,
    seed: int = 0,
    commit: str = "main",
    task: str = "qa",
    pdf: str = "",
    adapter: str = "",
    spawn: bool = False,
) -> None:
    """Run remotely, then write the returned files locally."""
    if task == "read":
        if not pdf:
            raise SystemExit("--task read needs --pdf PATH")
        source = pathlib.Path(pdf).resolve()
        reports = read.remote(source.read_bytes(), commit, adapter)
        tag = f"-{adapter}" if adapter else ""
        for suffix, text in reports.items():
            target = source.with_name(f"{source.stem}-report{tag}.{suffix}")
            target.write_text(text, encoding="utf-8")
            print(f"Wrote {target}")
        return
    if not run_id:
        raise SystemExit("--run-id is required for eval tasks")
    if spawn:
        # With --detach the spawned job outlives the local client (a blocking .remote() call
        # is cancelled when the client is killed). Fetch the results from the volume later.
        call = evaluate.spawn(run_id, n, seed, commit, task, adapter)
        print(f"Spawned {call.object_id}; when done: "
              f"modal volume get chartreader-runs {run_id} results/")
        return
    files = evaluate.remote(run_id, n, seed, commit, task, adapter)
    out_dir = pathlib.Path(__file__).resolve().parents[1] / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    print(files.get("metrics.json", "no metrics.json returned"))
