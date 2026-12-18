# Charts for blind readers

Give it a PDF: it finds each chart, extracts the data behind it as a table, writes a short
spoken-style summary ("sales rose steadily until March, then fell 40%"), and answers follow-up
questions, with output built for screen readers (NVDA, JAWS, VoiceOver).

Under the hood: a small open vision-language model (`Qwen/Qwen3-VL-2B-Instruct`), LoRA fine-tuning
on free Kaggle GPUs, and strict evaluation on public chart benchmarks. Baseline first; every
improvement is reported as a measured delta, and every number in this README comes from a
`results/*/metrics.json` file produced by a command in this repo.

## Results

ChartQA test, relaxed accuracy (numeric answers within 5%, text answers exact, case-insensitive).

Baseline run in progress: the table is generated with `python scripts/results_table.py results`.

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -v

# Smoke run with a fake model (downloads ChartQA test from the Hugging Face Hub)
.venv\Scripts\chartreader eval --model fake --n 3 --out results/fake-smoke

# Real model (GPU; see notebooks/01_baseline_kaggle.ipynb for the free Kaggle run)
.venv\Scripts\python -m pip install -e ".[hf]"
.venv\Scripts\chartreader eval --model hf --n 500 --seed 0 --out results/qwen3vl2b-zeroshot-500
```

Runs resume: re-running the same command skips questions already answered. Reusing a run folder
with different settings is refused, so runs never get mixed.

## How it works

```
ChartQA (Hugging Face Hub) -> seeded subset -> ChartModel (fake | hf) -> predictions.jsonl -> metrics.json -> README table
```

- `src/chartreader/metrics.py`: relaxed accuracy.
- `src/chartreader/data.py`: ChartQA loading and seeded sampling.
- `src/chartreader/models/`: one `ChartModel` interface; `fake` backend for tests, `hf` backend for Transformers models.
- `src/chartreader/eval.py`: resumable evaluation; each run records model, adapter, prompt version, seed and git commit.

## Roadmap

1. **Evaluation harness + zero-shot baseline** (this milestone).
2. **PDF pipeline**: find charts, extract the data table, write the spoken summary, accessible HTML report; chart-to-table metric (RMS-F1).
3. **LoRA fine-tune** on Kaggle; same evaluation, delta reported.
4. **Follow-up questions**, optional Gemini comparison row, audio, showcase page.

## Privacy

Everything runs on open models by default. A later, optional Gemini backend would send chart images
to Google; on the free tier Google may use inputs to improve its products, so do not use it on
private documents. API keys go in `.env` (git-ignored), never in the code.
