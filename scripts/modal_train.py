"""Run `chartreader train` (LoRA fine-tune) on a Modal L4 GPU.

Usage (needs the Modal CLI and a Modal token; Modal is not a project dependency):

    # Check the collator on the real Qwen3-VL processor (CPU only, a few cents):
    modal run scripts/modal_train.py --check-collator-only

    # 100-step pilot to measure seconds/step and memory before paying for a full run:
    modal run --detach scripts/modal_train.py --name pilot --n-table 1000 --n-qa 1000 --max-steps 100

    # Full run (sizes chosen from the pilot's measured cost):
    modal run --detach scripts/modal_train.py --name lora-v1 --n-table 8000 --n-qa 8000

The adapter is written to the Modal volume `chartreader-adapters` at /adapters/<name>/adapter,
with training_config.json and train_log.jsonl. Re-running with the same --name and --resume
continues from the last checkpoint. Fetch the logs with
`modal volume get chartreader-adapters <name>/adapter/train_log.jsonl results/`.

The worker clones the public repo at the given commit (default: origin/main), so the
`git_commit` in training_config.json always points at public code.
"""

from __future__ import annotations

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
adapters = modal.Volume.from_name("chartreader-adapters", create_if_missing=True)
hf_cache = modal.Volume.from_name("chartreader-hf-cache", create_if_missing=True)
app = modal.App("chartreader-train", image=image)


def _run(*cmd: str, cwd: str | None = None) -> None:
    """Run a command in the container, echoing it; raise if it fails."""
    import subprocess

    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd)


def _install_repo(commit: str) -> None:
    """Clone the public repo at `commit` into /repo and install the package."""
    _run("git", "clone", "-q", REPO_URL, "/repo")
    _run("git", "checkout", "-q", commit, cwd="/repo")
    _run("git", "log", "--oneline", "-1", cwd="/repo")
    _run("pip", "install", "-q", "--no-deps", "-e", "/repo")


@app.function(timeout=30 * 60, volumes={"/root/.cache/huggingface": hf_cache})
def check_collator(commit: str) -> None:
    """Print what the collator supervises for one real ChartQA example and the processor."""
    _install_repo(commit)
    script = r"""
import sys
sys.path.insert(0, "/repo/src")
from transformers import AutoProcessor
from chartreader.train_data import build_mixture
from chartreader.sft import SFTCollator

processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
tok = processor.tokenizer
print("eos", repr(tok.eos_token), tok.eos_token_id, "pad", repr(tok.pad_token), tok.pad_token_id)
examples = build_mixture("val", n_table=2, n_qa=2, seed=0)
batch = SFTCollator(processor)(examples)
print({key: tuple(value.shape) for key, value in batch.items()})
for row, example in enumerate(examples):
    ids = batch["input_ids"][row].tolist()
    labels = batch["labels"][row].tolist()
    kept = [i for i, l in zip(ids, labels) if l != -100]
    print("---", example.id, example.task)
    print("target    :", repr(example.target[:200]))
    print("supervised:", repr(tok.decode(kept)[:200]))
    print("n_prompt  :", sum(1 for l in labels if l == -100), "n_supervised:", len(kept))
"""
    try:
        _run("python", "-c", script)
    finally:
        hf_cache.commit()


@app.function(
    # L4 first (cheapest with bf16); A10G (24 GB, bf16) when no L4 is free.
    gpu=["L4", "A10G"],
    timeout=12 * 60 * 60,
    volumes={"/adapters": adapters, "/root/.cache/huggingface": hf_cache},
)
def train(name: str, commit: str, options: list[str]) -> None:
    """Clone the repo at `commit` and run `chartreader train --out /adapters/<name>`."""
    import threading

    _install_repo(commit)
    _run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv")

    # Commit the volume every 10 minutes so checkpoints survive a killed container.
    stop = threading.Event()

    def _sync() -> None:
        while not stop.wait(600):
            adapters.commit()

    threading.Thread(target=_sync, daemon=True).start()
    try:
        _run("chartreader", "train", "--out", f"/adapters/{name}", *options, cwd="/repo")
        _run("nvidia-smi", "--query-gpu=memory.used", "--format=csv")
    finally:
        stop.set()
        adapters.commit()
        hf_cache.commit()


@app.local_entrypoint()
def main(
    name: str = "",
    commit: str = "main",
    n_table: int = 1000,
    n_qa: int = 1000,
    max_steps: int = 0,
    eval_steps: int = 200,
    save_steps: int = 200,
    resume: bool = False,
    check_collator_only: bool = False,
) -> None:
    """Check the collator or start a training run."""
    if check_collator_only:
        check_collator.remote(commit)
        return
    if not name:
        raise SystemExit("--name is required")
    options = [
        "--n-table", str(n_table), "--n-qa", str(n_qa), "--max-steps", str(max_steps),
        "--eval-steps", str(eval_steps), "--save-steps", str(save_steps),
    ]
    if resume:
        options.append("--resume")
    # spawn + --detach: the job runs on Modal on its own. A blocking .remote() call is
    # cancelled when the local client is killed, even with --detach.
    call = train.spawn(name, commit, options)
    print(f"Spawned training call {call.object_id}; follow it with `modal app logs`.")
