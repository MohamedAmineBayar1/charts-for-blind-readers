# Milestone 2: PDF pipeline + chart-to-table evaluation, implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `chartreader read report.pdf --out report.html` finds each chart, extracts its data table,
writes a spoken-style summary and saves a screen-reader-friendly HTML report; and
`chartreader eval-table` scores chart-to-table extraction on ChartQA with RMS-F1, baseline first.

**Architecture:** `pdf.py` finds chart candidates (embedded images + clusters of vector drawings) with
PyMuPDF and renders each to a PIL image. The `ChartModel` interface gains `is_chart`, `to_table` and
`summarize`. `table.py` parses model output into a `Table`; `table_metrics.py` ports DePlot's RMS-F1.
`reader.py` chains it all; `report.py` writes semantic HTML. The eval runner is generalised so QA and
table evals share the resumable JSONL machinery. Modal runs the GPU parts.

**Tech Stack:** Python 3.10+, PyMuPDF (`pymupdf`, AGPL-3.0: fine for this open-source repo), SciPy
(`linear_sum_assignment`, as in DePlot's reference metric), existing stack.

**Spec:** `docs/superpowers/specs/2026-12-18-charts-for-blind-readers-design.md`

## Global Constraints

- Everything in Milestone 1's Global Constraints still holds (PowerShell 5, Python 3.10, UTF-8 files, readable code, no `&&`, never push, tests offline and GPU-free).
- New approved runtime dependencies: `pymupdf`, `scipy`. Nothing else.
- Prompt versions: `qa-v1` (unchanged), `table-v1`, `summary-v1`, `chartcheck-v1`. Changing any prompt text means bumping its version.
- Table data: `ahmed-masry/ChartQA` repo file `ChartQA Dataset.zip`, folder `ChartQA Dataset/test/`: `png/<id>.png` + `tables/<id>.csv` (1,509 charts). Read via `huggingface_hub.HfFileSystem` + `zipfile`; cache extracted files under `~/.cache/chartreader/chartqa-tables/<split>/`.
- Default table-eval subset: 300 charts, seed 0. Each `metrics.json` for a table run records `task: "table"`, `rms_precision`, `rms_recall`, `rms_f1`, plus the Milestone 1 keys (with `prompt_version: "table-v1"`). QA runs gain `task: "qa"`; old QA results stay valid (missing `task` = `qa`).
- HTML report: `<html lang="en">`, one `<h1>`, one `<section>` per chart with `<h2>`, summary in a `<p>`, the chart image with `alt` = the summary, a `<table>` with `<caption>`, `<th scope="col">` headers and `<th scope="row">` first cells. No JavaScript. Usable with images and CSS off.

## Review Focus

1. Model returns a table with ragged rows, a stray header separator, or prose around it: `parse_table` must still return the table part, padding short rows (Task 1).
2. Model returns no table at all: the report still shows the summary and says "The data table could not be extracted." instead of crashing (Task 7).
3. A PDF with no charts (text only) or a scanned page: report says "No charts found." and exits 0 (Task 6 / Task 7).
4. Tiny images (logos, icons) must not become chart candidates: minimum 120x120 PDF points (Task 6).
5. Table values with units/commas ("1,234", "45%", "$3.5") must count as numbers in RMS-F1 (Task 2, reuse `metrics.parse_number`).

---

### Task 1: Table type and parsing

**Files:** Create `src/chartreader/table.py`; Test `tests/test_table.py`.

**Interfaces:**
- Produces: `@dataclass(frozen=True) Table(header: tuple[str, ...], rows: tuple[tuple[str, ...], ...])`;
  `parse_table(text: str) -> Table | None` (Markdown pipe tables, CSV, or `a | b` lines; ignores prose lines and `---` separators; pads short rows with `""`, truncates long ones; returns None when fewer than 1 header + 1 data row);
  `table_from_csv(text: str) -> Table` (stdlib `csv`); `Table.to_markdown() -> str`.
- [ ] Tests: `test_parse_markdown_table`, `test_parse_csv_table`, `test_parse_ignores_prose_and_separator`, `test_parse_pads_ragged_rows`, `test_parse_returns_none_without_table`, `test_table_from_csv_quoted_header` (use the real header `Country,"Share of children who are wasted, 2010"`), `test_to_markdown_roundtrip`.
- [ ] Fail, implement, pass, commit `Add Table type and tolerant table parsing`.

### Task 2: RMS-F1 chart-to-table metric

**Files:** Create `src/chartreader/table_metrics.py`; Modify `pyproject.toml` (add `pymupdf`, `scipy` to dependencies); Test `tests/test_table_metrics.py`.

**Interfaces:**
- Consumes: `Table`, `metrics.parse_number`.
- Produces: `rms_scores(pred: Table, target: Table) -> dict[str, float]` with keys `precision`, `recall`, `f1`; `mean_rms(scores: Iterable[dict]) -> dict[str, float]`.
- [ ] Step 1: Read the reference implementation in google-research `deplot/metrics.py` (`table_datapoints_precision_recall` and helpers, the RMS metric of the DePlot paper, Liu et al. 2023). Port it faithfully: triples (row header, column header, value), key similarity by normalized Levenshtein with the reference threshold, numeric relative distance with the reference threshold, optimal matching with `scipy.optimize.linear_sum_assignment`. Write the reference's constants and the source URL + commit in the module docstring. Implement Levenshtein in-module (no new dependency).
- [ ] Tests: `test_identical_tables_score_1`, `test_empty_prediction_scores_0`, `test_close_numbers_partial_credit` (value off by 5% scores between 0 and 1), `test_transposed_table_still_matches` (rows/columns swapped scores 1.0 if the reference handles transposition; otherwise assert the reference's behaviour and say so in the test docstring), `test_number_formats_parse` ("1,234" vs "1234" = full credit).
- [ ] Fail, implement, pass, commit `Add DePlot RMS-F1 chart-to-table metric`.

### Task 3: ChartQA table data

**Files:** Modify `src/chartreader/data.py`; Test `tests/test_data.py`.

**Interfaces:**
- Produces: `@dataclass(frozen=True) ChartTableExample(id: str, image: Image.Image, table: Table)`;
  `table_examples_from_files(pairs: Iterable[tuple[str, bytes, str]]) -> list[ChartTableExample]` (id, png bytes, csv text; ids are the file stem, sorted);
  `load_chartqa_tables(split: str = "test") -> list[ChartTableExample]` (extract that split's `png/` + `tables/` from the zip once into the cache dir, then read from disk). `sample` from Milestone 1 works unchanged on these.
- [ ] Tests (offline, in-memory PNG + CSV bytes): `test_table_examples_from_files_sorted_ids`, `test_table_examples_parse_csv`.
- [ ] Verify once with network: `load_chartqa_tables("test")` returns 1,509 examples. Commit `Load ChartQA chart data tables`.

### Task 4: Model interface for tables, summaries, chart check

**Files:** Modify `src/chartreader/models/base.py`, `fake.py`, `hf.py`; Test `tests/test_models.py`.

**Interfaces:**
- Produces in `base.py`: `TABLE_PROMPT_VERSION = "table-v1"`, `SUMMARY_PROMPT_VERSION = "summary-v1"`, `CHARTCHECK_PROMPT_VERSION = "chartcheck-v1"`;
  `table_prompt() -> str` ("Extract the data shown in this chart as a Markdown table. Use the chart's labels as the header and first column. Output only the table."),
  `summary_prompt(table_markdown: str | None) -> str` (2-3 sentences, plain spoken English for a blind listener, lead with the main trend, name the largest and smallest values with numbers, no visual words like "as you can see"; include the table when given),
  `chartcheck_prompt() -> str` ("Is this image a data chart or graph (bar, line, pie, scatter, area)? Answer yes or no.");
  `ChartModel` gains `is_chart(image) -> bool`, `to_table(image) -> str` (raw text), `summarize(image, table: Table | None) -> str`.
- `HFModel`: one private `_generate(image, prompt, max_new_tokens)`; `answer` uses 16 tokens, `to_table` 512, `summarize` 160, `is_chart` 4 (true when the reply starts with "yes", case-insensitive).
- `FakeModel(answers=None, default="0", table_text="| a | b |\n|---|---|\n| x | 1 |", summary="A fake summary.", chart=True)`.
- [ ] Tests: `test_fake_model_table_and_summary`, `test_summary_prompt_includes_table`, `test_chartcheck_prompt_is_yes_no`. Fail, implement, pass, commit `Add table, summary and chart-check to the model interface`.

### Task 5: Table eval runner, CLI and Modal

**Files:** Modify `src/chartreader/eval.py`, `src/chartreader/cli.py`, `scripts/modal_eval.py`, `scripts/results_table.py`; Test `tests/test_eval.py`, `tests/test_cli.py`, `tests/test_results_table.py`.

**Interfaces:**
- Produces: `run_table_eval(model, examples: list[ChartTableExample], out_dir, *, split, n, seed) -> dict`, same resumable rules as `run_eval` (shared private helpers, config check, truncated-line tolerance); each JSONL line: `id`, `prediction` (raw text), `target` (markdown), `precision`, `recall`, `f1`. `run_eval` adds `"task": "qa"` to config/metrics.
  CLI `eval-table --model --model-id --adapter-id --split test --n 300 --seed 0 --out`.
  `modal_eval.py` gains `--task qa|table` (default qa).
  `build_table` renders two tables: QA (as now; rows without `task` count as qa) and "Chart-to-table (RMS-F1 %)" with columns Model, Adapter, Prompt, Split, N, Precision, Recall, F1, Commit.
- [ ] Tests: `test_run_table_eval_scores_and_resumes` (FakeModel table identical to target for 1 of 2 examples → f1 mean 0.5 or above with exact value from the metric; second run makes no model calls), `test_cli_eval_table_fake` (monkeypatched loader), `test_build_table_has_both_sections`.
- [ ] Fail, implement, pass; existing results/*.json still render. Commit `Add chart-to-table eval runner, CLI and Modal task`.

### Task 6: Chart candidates in PDFs

**Files:** Create `src/chartreader/pdf.py`; Test `tests/test_pdf.py` (fixtures built with PyMuPDF in the test, no binary files committed).

**Interfaces:**
- Produces: `@dataclass(frozen=True) ChartCandidate(page: int, bbox: tuple[float, float, float, float], image: Image.Image, source: str)` (`page` 1-based, `source` "image" or "vector");
  `find_chart_candidates(pdf_path: Path, min_size: float = 120.0, dpi: int = 144) -> list[ChartCandidate]`: embedded images via `page.get_image_info()`; vector graphics via `page.cluster_drawings()`; keep boxes with both sides ≥ `min_size` points; merge boxes overlapping > 50%; render each box with `page.get_pixmap(clip=bbox, dpi=dpi)`; order by page, then top-to-bottom.
- [ ] Tests: `test_finds_embedded_chart_image`, `test_finds_vector_chart` (draw axes + 5 bars with `page.draw_rect`), `test_ignores_small_logo` (60x60 image), `test_text_only_pdf_has_no_candidates`, `test_candidates_ordered_by_page_then_top`.
- [ ] Fail, implement, pass, commit `Find chart candidates in PDFs with PyMuPDF`.

### Task 7: Reader pipeline, accessible HTML report, `read` command

**Files:** Create `src/chartreader/reader.py`, `src/chartreader/report.py`; Modify `src/chartreader/cli.py`; Test `tests/test_reader.py`, `tests/test_report.py`.

**Interfaces:**
- Consumes: `find_chart_candidates`, `ChartModel`, `parse_table`, `Table`.
- Produces: `@dataclass ChartResult(index: int, page: int, image: Image.Image, table: Table | None, summary: str)`;
  `read_pdf(pdf_path: Path, model: ChartModel) -> list[ChartResult]` (candidate → `is_chart` → `to_table` → `parse_table` → `summarize(image, table)`; non-charts dropped; index counts kept charts from 1);
  `render_report(results: list[ChartResult], title: str) -> str` (HTML per Global Constraints; image embedded as base64 PNG; `<caption>` = "Data for chart N, page P"; no-table text "The data table could not be extracted."; zero results → "No charts found.");
  `render_text(results) -> str` (plain-text version: heading line, summary, table as "Column: value" lines per row, for screen readers and TTS);
  CLI `read PDF --model fake|hf --model-id --out report.html` (also writes `report.txt` next to it).
- [ ] Tests: `test_read_pdf_drops_non_charts` (FakeModel with `chart=False` → []), `test_read_pdf_with_fake_model` (vector-chart fixture → 1 result with parsed table), `test_report_accessibility_structure` (parse with `html.parser`: `lang="en"`, one h1, `th[scope=col]`, `th[scope=row]`, caption text, img alt = summary, no `<script>`), `test_report_without_table_message`, `test_report_no_charts_message`, `test_render_text_reads_rows`, `test_cli_read_fake` (writes both files, exit 0).
- [ ] Fail, implement, pass, commit `Add PDF reader pipeline and accessible HTML report`.

### Task 8: Real runs and README (run by the orchestrator, not a worker)

- [ ] `scripts/make_demo_pdf.py`: builds `examples/demo.pdf` (3 ChartQA test charts with short paragraphs, attribution line with the GPL-3.0 notice) using PyMuPDF.
- [ ] Modal: add `read` task to `scripts/modal_eval.py` (`--task read --pdf examples/demo.pdf`), returning `report.html` + `report.txt` into `examples/`.
- [ ] Modal: `--task table --n 300` baseline; recompute RMS-F1 locally from predictions; inspect 10 predictions by eye.
- [ ] README: chart-to-table table, link to `examples/report.html`, "How it works" diagram updated, screen-reader notes. Commit, push.
