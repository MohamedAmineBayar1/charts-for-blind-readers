# Milestone 1: evaluation harness + baseline, implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A public-ready repo that scores a small open VLM zero-shot on ChartQA with the standard
relaxed-accuracy metric, reproducibly, and shows the baseline in the README.

**Architecture:** A `chartreader` Python package with a pure metrics module, a dataset loader that
yields `ChartQAExample`s, a `ChartModel` protocol with `fake` and `hf` backends, and a resumable
eval runner that writes `predictions.jsonl` + `metrics.json` per run. A CLI wraps it; a Kaggle
notebook runs the GPU baseline; a script renders the README table from `results/` only.

**Tech Stack:** Python 3.10+, pytest, Hugging Face `datasets`, Pillow; optional extra `hf`:
torch, transformers, accelerate. GitHub Actions for CI.

**Spec:** `docs/superpowers/specs/2026-12-18-charts-for-blind-readers-design.md`

## Global Constraints

- Windows + PowerShell 5: every documented command must work in PowerShell 5 (no `&&`; use `;`).
- Python 3.10 compatible (no 3.11-only syntax/stdlib).
- No dependency outside the approved list: runtime `datasets`, `pillow`; extra `hf`: `torch`,
  `transformers`, `accelerate`; extra `dev`: `pytest`. Anything else: stop and ask.
- Secrets only in `.env` (git-ignored); `.env.example` holds `GEMINI_API_KEY=` empty.
- Default model id: `Qwen/Qwen3-VL-2B-Instruct`. Dataset: `HuggingFaceM4/ChartQA`, split `test`.
- Default subset: 500 examples, seed `0`. Relaxed accuracy tolerance: 5% (`0.05`).
- Every `metrics.json` records: `model_id`, `adapter_id` (or null), `prompt_version`, `split`,
  `n`, `seed`, `git_commit`, `relaxed_accuracy`, `n_scored`.
- Never push. Commit per task.
- Tests must pass without a GPU and without network (CI has neither GPU nor HF downloads).

## Review Focus

1. Numeric answers with formatting ("1,200", "45%", "$3.5", "12.0") must compare numerically: test in Task 1.
2. Target equal to 0 must require an exact numeric match (no division by zero): test in Task 1.
3. Verbose model output ("The answer is 45.") must be cut to the answer before scoring: test in Task 1 (`normalize_prediction`).
4. A run killed mid-write (last JSONL line truncated) must resume without crashing and without double-counting: test in Task 4.
5. Re-running with a different `n`/`seed` into the same output folder must refuse rather than mix runs: test in Task 4.

---

### Task 1: Project scaffold + metrics

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `README.md` (stub: title, one-paragraph pitch, "Results: coming"), `src/chartreader/__init__.py`, `src/chartreader/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces: `parse_number(s: str) -> float | None`, `normalize_prediction(s: str) -> str`,
  `relaxed_match(pred: str, target: str, tol: float = 0.05) -> bool`,
  `relaxed_accuracy(pairs: Iterable[tuple[str, str]], tol: float = 0.05) -> float`

- [ ] **Step 1: Write the failing tests** (`.gitignore` covers `.env`, `.venv/`, `__pycache__/`, `results/**/predictions.jsonl` is NOT ignored, `*.egg-info`, `.pytest_cache/`)

```python
from chartreader.metrics import parse_number, normalize_prediction, relaxed_match, relaxed_accuracy

def test_parse_number_formats():
    assert parse_number("1,200") == 1200.0
    assert parse_number("45%") == 45.0
    assert parse_number("$3.5") == 3.5
    assert parse_number("-0.25") == -0.25
    assert parse_number("Yes") is None

def test_normalize_prediction_cuts_verbose_output():
    assert normalize_prediction("The answer is 45.") == "45"
    assert normalize_prediction("  Yes. ") == "Yes"
    assert normalize_prediction("Answer: Brazil") == "Brazil"

def test_relaxed_match_numeric_tolerance():
    assert relaxed_match("104", "100")
    assert relaxed_match("105", "100")
    assert not relaxed_match("106", "100")
    assert relaxed_match("12.0", "12")

def test_relaxed_match_zero_target_exact():
    assert relaxed_match("0", "0")
    assert not relaxed_match("0.01", "0")

def test_relaxed_match_text_case_insensitive():
    assert relaxed_match("yes", "Yes")
    assert not relaxed_match("Brazil", "Chile")

def test_relaxed_accuracy():
    assert relaxed_accuracy([("1", "1"), ("2", "9")]) == 0.5
    assert relaxed_accuracy([]) == 0.0
```

- [ ] **Step 2: Run** `python -m pytest tests/test_metrics.py -v`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement** in `src/chartreader/metrics.py`. `relaxed_match`: apply `normalize_prediction` to pred; if both parse as numbers, `target == 0` → equality, else `abs(p - t) / abs(t) <= tol`; otherwise case-insensitive stripped string equality. `normalize_prediction`: strip; drop a leading "the answer is"/"answer:" (case-insensitive); strip trailing `.`. `pyproject.toml`: setuptools, `src` layout, package `chartreader`, `requires-python = ">=3.10"`, deps/extras exactly as in Global Constraints, console script `chartreader = "chartreader.cli:main"`.
- [ ] **Step 4: Run** `pip install -e ".[dev]"` then `python -m pytest tests/test_metrics.py -v`. Expected: 6 passed.
- [ ] **Step 5: Commit** `git add -- pyproject.toml .gitignore .env.example README.md src tests` ; `git commit -m "Add project scaffold and ChartQA relaxed-accuracy metric"`

### Task 2: ChartQA data loading

**Files:**
- Create: `src/chartreader/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) ChartQAExample(id: str, image: PIL.Image.Image, question: str, answer: str)`;
  `examples_from_records(records: Iterable[dict], split: str) -> list[ChartQAExample]`
  (record keys as on the Hub: `image`, `query`, `label` (list[str]); `id` = `f"{split}-{index}"`, `answer` = `label[0]`);
  `sample(examples: list[ChartQAExample], n: int | None, seed: int) -> list[ChartQAExample]` (n None = all; order deterministic for a seed);
  `load_chartqa(split: str = "test") -> list[ChartQAExample]` (calls `datasets.load_dataset("HuggingFaceM4/ChartQA", split=split)`, then `examples_from_records`).

- [ ] **Step 1: Write the failing tests** with records built in memory (`Image.new("RGB", (4, 4))`):
  `test_examples_from_records_ids_and_answer` (ids `test-0`, `test-1`; answer is `label[0]`),
  `test_sample_is_deterministic` (same seed → same ids; different seed → different order on 50 items),
  `test_sample_n_larger_than_data_returns_all`, `test_sample_none_returns_all`.
- [ ] **Step 2: Run** `python -m pytest tests/test_data.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `data.py`; `sample` uses `random.Random(seed).sample` (import `datasets` inside `load_chartqa` only, so tests need no network).
- [ ] **Step 4: Run** `python -m pytest tests -v`. Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Add ChartQA loading and seeded sampling" -- src/chartreader/data.py tests/test_data.py` (after `git add` of both).

### Task 3: Model protocol, fake and Hugging Face backends

**Files:**
- Create: `src/chartreader/models/__init__.py`, `src/chartreader/models/base.py`, `src/chartreader/models/fake.py`, `src/chartreader/models/hf.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Produces: `class ChartModel(Protocol)`: `model_id: str`, `adapter_id: str | None`, `answer(self, image: Image.Image, question: str) -> str`;
  `PROMPT_VERSION = "qa-v1"` and `qa_prompt(question: str) -> str` in `base.py` (text: `"Answer the question about this chart with a single word or number only.\nQuestion: {question}"`);
  `FakeModel(answers: dict[str, str] | None = None, default: str = "0")` returns `answers.get(question, default)`, `model_id = "fake"`;
  `HFModel(model_id: str = "Qwen/Qwen3-VL-2B-Instruct", adapter_id: str | None = None, load_in_4bit: bool = False, max_new_tokens: int = 16)` using `AutoProcessor` + `AutoModelForImageTextToText`, chat template with one image + `qa_prompt`, greedy decoding, returns decoded new tokens stripped;
  `get_model(name: str, **kwargs) -> ChartModel` (`"fake"` | `"hf"`; unknown name → `ValueError`).
- `summarize`/`to_table` from the spec arrive in Milestone 2; do not add them now.

- [ ] **Step 1: Write the failing tests**: `test_fake_model_answers`, `test_get_model_fake`, `test_get_model_unknown_raises`, `test_qa_prompt_contains_question`, and `test_hf_model_smoke` marked `@pytest.mark.skipif(not os.environ.get("CHARTREADER_HF_SMOKE"), reason="needs model download")` asserting a non-empty string answer on a blank image.
- [ ] **Step 2: Run** `python -m pytest tests/test_models.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Import torch/transformers inside `HFModel.__init__` only. 4-bit path is off by default (bitsandbytes is not an approved dependency; raise a clear `ImportError` message if requested and missing). If `adapter_id` is set, require `peft` lazily with the same clear error (approved in Milestone 3).
- [ ] **Step 4: Run** `python -m pytest tests -v`. Expected: all pass, 1 skipped.
- [ ] **Step 5: Commit** `git commit -m "Add ChartModel protocol with fake and Hugging Face backends"`

### Task 4: Resumable eval runner

**Files:**
- Create: `src/chartreader/eval.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `ChartQAExample`, `ChartModel`, `PROMPT_VERSION`, `relaxed_match`.
- Produces: `run_eval(model: ChartModel, examples: list[ChartQAExample], out_dir: Path, *, split: str, n: int | None, seed: int) -> dict` returning the metrics dict (keys exactly as in Global Constraints) and writing `out_dir/predictions.jsonl` (one line per example: `id`, `question`, `answer`, `prediction`, `correct`) and `out_dir/metrics.json`; also writes `out_dir/run_config.json` (`model_id`, `adapter_id`, `prompt_version`, `split`, `n`, `seed`) on first start.
  `git_commit()` helper returns `git rev-parse HEAD` or `"unknown"`.

- [ ] **Step 1: Write the failing tests** using `FakeModel` and in-memory examples, `tmp_path`:
  `test_run_eval_scores_and_writes_files` (3 examples, 2 correct → `relaxed_accuracy == 2/3`, `n_scored == 3`, 3 JSONL lines);
  `test_run_eval_resumes_without_recomputing` (first run on 2 of 3 examples via a model that raises on the 3rd; second run with a counting model calls `answer` once; final `n_scored == 3`);
  `test_run_eval_tolerates_truncated_last_line` (write 1 valid line + `'{"id": "test-1", "pred'`; run completes, 3 unique ids in file, `n_scored == 3`);
  `test_run_eval_refuses_mismatched_config` (existing `run_config.json` with seed 0, rerun with seed 1 → `ValueError`).
- [ ] **Step 2: Run** `python -m pytest tests/test_eval.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** On start: compare/write `run_config.json`; read existing JSONL, skipping unparsable lines, and rewrite the file with only valid lines; append each new prediction and flush per example. Metrics are computed from the file, never from memory.
- [ ] **Step 4: Run** `python -m pytest tests -v`. Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Add resumable ChartQA eval runner"`

### Task 5: CLI, results table, CI

**Files:**
- Create: `src/chartreader/cli.py`, `scripts/results_table.py`, `.github/workflows/ci.yml`
- Test: `tests/test_cli.py`, `tests/test_results_table.py`

**Interfaces:**
- Consumes: `load_chartqa`, `sample`, `get_model`, `run_eval`.
- Produces: `main(argv: list[str] | None = None) -> int` with subcommand
  `eval --model {fake,hf} --model-id ID --adapter-id ID --split test --n 500 --seed 0 --out results/<run_id>`
  (`--n 0` = full split). Prints the metrics JSON. `scripts/results_table.py`: `build_table(results_dir: Path) -> str`
  returns a Markdown table (columns: Model, Adapter, Prompt, Split, N, Relaxed acc. (%) with 1 decimal, Commit (7 chars)), sorted by model then adapter; `python scripts/results_table.py results` prints it.

- [ ] **Step 1: Write the failing tests**: `test_cli_eval_fake` (monkeypatch `chartreader.cli.load_chartqa` to return 5 in-memory examples; `main(["eval","--model","fake","--n","3","--out",str(tmp_path)])` returns 0 and `metrics.json` has `n_scored == 3`); `test_build_table` (two fake `metrics.json` files → header row plus 2 rows, accuracy `66.7`).
- [ ] **Step 2: Run** `python -m pytest tests -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** with `argparse`. CI: `ubuntu-latest`, Python 3.10 and 3.12, `pip install -e ".[dev]"`, `python -m pytest -v`.
- [ ] **Step 4: Run** `python -m pytest tests -v` and `chartreader eval --model fake --n 3 --out results/fake-smoke` (uses the network once to fetch ChartQA test). Expected: all tests pass; metrics JSON printed. Delete `results/fake-smoke` afterwards.
- [ ] **Step 5: Commit** `git commit -m "Add CLI, README results table builder and CI"`

### Task 6: Kaggle baseline notebook + README

**Files:**
- Create: `notebooks/01_baseline_kaggle.ipynb`
- Modify: `README.md`

- [ ] **Step 1: Notebook cells:** clone repo (owner pushes first) or upload as Kaggle dataset; `pip install -e ".[hf]"`; `chartreader eval --model hf --n 500 --seed 0 --out results/qwen3vl2b-zeroshot-500`; then `--n 0 --out results/qwen3vl2b-zeroshot-full`; zip `results/` for download. A markdown cell states GPU type and wall time.
- [ ] **Step 2: README:** pitch, why (accessibility), architecture sketch, "Results" section pasted from `python scripts/results_table.py results` (only rows backed by committed `results/*/metrics.json`), "Reproduce" with PowerShell commands, roadmap (Milestones 2–4), data/privacy note on optional Gemini.
- [ ] **Step 3: Verify** `python scripts/results_table.py results` output equals the README table.
- [ ] **Step 4: Commit** `git commit -m "Add Kaggle baseline notebook, baseline results and README"`
