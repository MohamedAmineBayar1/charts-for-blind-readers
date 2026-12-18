# Milestone 3: LoRA fine-tune of Qwen3-VL-2B, implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune `Qwen/Qwen3-VL-2B-Instruct` with LoRA on ChartQA **train** (chart-to-table and
question answering, same prompts as the evaluations), choose the checkpoint on **val**, then re-run
the exact Milestone 1-2 evaluations on **test** and report the deltas.

**Architecture:** `train_data.py` turns ChartQA train records into `SFTExample`s (image, prompt,
target, task) using the evaluation prompt functions, so training and evaluation prompts can never
drift. `sft.py` holds the model-free pieces (label masking, chat building) so they are unit-tested
without a GPU. `train.py` runs a Hugging Face `Trainer` with a PEFT LoRA adapter and saves the
adapter with its config and git commit. Modal runs training (L4) and evaluation with the adapter
read from a Modal volume.

**Tech Stack:** existing stack + `peft` (approved), added to the `hf` extra only.

**Spec:** `docs/superpowers/specs/2026-12-18-charts-for-blind-readers-design.md`

## Global Constraints

- Milestone 1-2 Global Constraints hold (PowerShell 5, Python 3.10, UTF-8 files, readable code, tests offline and GPU-free, never push from a worker, commit by path).
- New dependency: `peft`, in the `hf` extra only. Nothing else.
- **No test data in training or model selection.** Training uses ChartQA `train` only; checkpoint choice and early stopping use `val` only; `test` is touched once per final adapter.
- Prompts: training uses `qa_prompt(question)` and `table_prompt()` from `chartreader.models.base` verbatim. Targets: QA = `label[0]`; table = `Table.to_markdown()` of the ChartQA CSV.
- Loss only on the assistant answer tokens (prompt and image tokens masked with `-100`).
- LoRA defaults: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` **of the language model only** (vision tower frozen). Optimiser AdamW, `learning_rate=1e-4`, cosine schedule, `warmup_ratio=0.03`, bf16, gradient checkpointing, per-device batch 1 with `gradient_accumulation_steps=16`, seed 0.
- Every adapter folder contains `adapter_config.json`, the adapter weights, `training_config.json` (all hyperparameters, data sizes and seeds, base model id, git commit) and `train_log.jsonl` (step, loss, lr; val loss at each eval).
- Adapters are not committed to git (size); they live on the Modal volume `chartreader-adapters`. Publishing to the Hugging Face Hub is a later decision for the owner.

## Review Focus

1. A label mask that leaves prompt or image tokens in the loss (silently trains the model to repeat prompts): unit-tested in Task 2 against a hand-built token sequence.
2. A test-split id leaking into training: Task 1 asserts training ids come only from the requested split.
3. Very long targets (tables up to ~60 rows) blowing memory: `max_target_tokens=512` truncation, tested in Task 2.
4. Charts without a table file or QA records without a label: skipped and counted, not crashing (Task 1).
5. Resuming a killed training run: `Trainer` checkpoints every `save_steps` to the volume; `train.py --resume` continues (Task 3).

---

### Task 1: Training data

**Files:** Create `src/chartreader/train_data.py`; Test `tests/test_train_data.py`.

**Interfaces:**
- Consumes: `ChartQAExample`, `ChartTableExample`, `load_chartqa(split)`, `load_chartqa_tables(split)`, `sample`, `qa_prompt`, `table_prompt`.
- Produces: `@dataclass(frozen=True) SFTExample(id: str, task: str, png: bytes | None, image_obj: Image.Image | None, prompt: str, target: str)` with property `image -> Image.Image` (decode `png` when set, else return `image_obj`); 
  `sft_from_tables(examples: list[ChartTableExample]) -> list[SFTExample]` (task "table", prompt `table_prompt()`, target `table.to_markdown()`, skip tables with no rows);
  `sft_from_qa(examples: list[ChartQAExample]) -> list[SFTExample]` (task "qa", prompt `qa_prompt(question)`, target `answer`, skip empty answers);
  `build_mixture(split: str, n_table: int, n_qa: int, seed: int) -> list[SFTExample]` (seeded samples of each, then one seeded shuffle; ids prefixed `table:` / `qa:`).
- [ ] Tests (in-memory, monkeypatched loaders): `test_sft_from_tables_uses_eval_prompt_and_markdown`, `test_sft_from_qa_uses_eval_prompt`, `test_skips_empty_tables_and_answers`, `test_build_mixture_sizes_and_determinism`, `test_build_mixture_only_requested_split` (loaders record the split they were called with; assert only "train").
- [ ] Fail, implement, pass, commit `Add SFT training data from ChartQA train`.

### Task 2: Chat building and label masking (model-free)

**Files:** Create `src/chartreader/sft.py`; Test `tests/test_sft.py`.

**Interfaces:**
- Produces: `chat_messages(prompt: str, target: str | None) -> list[dict]` (user turn with `{"type": "image"}` + text prompt; assistant turn with the target when given — same structure `HFModel._generate` uses);
  `mask_prompt_labels(input_ids: list[int], prompt_length: int, pad_id: int) -> list[int]` (labels = input ids, first `prompt_length` positions and pad positions set to -100);
  `truncate_target_ids(target_ids: list[int], max_tokens: int, eos_id: int) -> list[int]` (keep at most `max_tokens`, always ending with `eos_id`);
  `class SFTCollator(processor, max_target_tokens: int = 512)`: `__call__(batch: list[SFTExample]) -> dict` — for each example builds the prompt-only chat (with `add_generation_prompt=True`) to get `prompt_length` in tokens *after* image expansion (run the processor on prompt-only text + image and take its `input_ids` length), then the full chat; pads; returns `input_ids`, `attention_mask`, `labels`, and the processor's vision tensors.
- [ ] Tests: `test_chat_messages_with_and_without_target`, `test_mask_prompt_labels` (ids `[5,6,7,8,9,0,0]`, prompt_length 3, pad 0 → `[-100,-100,-100,8,9,-100,-100]`), `test_truncate_target_ids_keeps_eos`, `test_collator_masks_prompt_with_fake_processor` (a tiny fake processor class in the test that tokenizes by characters and expands `{"type": "image"}` to 4 image tokens; assert no label before the assistant text is ≠ -100 and the target characters are all present in labels).
- [ ] Fail, implement, pass, commit `Add chat building, label masking and SFT collator`.

### Task 3: Training entry point

**Files:** Create `src/chartreader/train.py`; Modify `src/chartreader/cli.py`, `pyproject.toml` (`peft` in `hf` extra); Test `tests/test_train.py`.

**Interfaces:**
- Produces: `@dataclass TrainConfig` with every Global Constraints hyperparameter as a field plus `base_model_id`, `n_table`, `n_qa`, `n_val_table`, `n_val_qa`, `max_steps` (0 = one epoch), `eval_steps=200`, `save_steps=200`, `output_dir`; `TrainConfig.to_json() -> str`;
  `train_lora(config: TrainConfig, resume: bool = False) -> Path` (imports torch/transformers/peft lazily; builds train mixture from `train` and a val mixture from `val`; `Trainer` with `SFTCollator`; `load_best_model_at_end=True` on val loss; writes adapter, `training_config.json` incl. `git_commit`, `train_log.jsonl`; returns the adapter path);
  CLI `train --out DIR [--n-table N] [--n-qa N] [--max-steps N] [--resume]`.
- [ ] Tests (no GPU): `test_train_config_defaults_match_plan` (every constant from Global Constraints), `test_train_config_json_roundtrip`, `test_cli_train_requires_hf_extra` (without torch installed, `train` exits with a clear message naming `pip install -e ".[hf]"`, not a traceback).
- [ ] Fail, implement, pass, commit `Add LoRA training entry point`.

### Task 4: Modal training, pilot, full run (orchestrator)

- [ ] `scripts/modal_train.py`: L4, volumes `chartreader-adapters` (`/adapters`) and the HF cache; clones the repo at a commit, installs `.[hf]` deps in the image, runs `chartreader train`; detached; resumable.
- [ ] Pilot: 100 steps on 1,000 table + 1,000 QA examples. Record seconds/step, GPU memory, loss curve. Decide the full-run size from measured cost (target ≤ $10 of credit), write the numbers in the README.
- [ ] Full run; pick the checkpoint with the lowest val loss (Trainer `load_best_model_at_end`).

### Task 5: Evaluate the adapter and report deltas (orchestrator)

- [ ] `scripts/modal_eval.py`: mount `chartreader-adapters`; `--adapter-id /adapters/<name>`.
- [ ] Run: QA full test (2,500), table test 300, both with the adapter, same seeds and prompts. Recompute scores locally from predictions.
- [ ] Re-read the demo PDF with the adapter (`--task read`), compare the three charts with the zero-shot report.
- [ ] README: results table rows with the adapter, a delta line per metric (QA accuracy, RMS-F1, RMS-F1 % ignored), training cost and time, what improved and what did not.
