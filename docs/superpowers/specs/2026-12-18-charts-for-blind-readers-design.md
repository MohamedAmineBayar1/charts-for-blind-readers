# Charts for blind readers: design

Date: 2026-12-18. Status: approved by the owner as "just start creating"; every choice below
not stated by the owner is marked *(call)* and can be changed.

## Intent

A portfolio project for Mohamed Amine Bayar (AI Engineering, ESPRIT) aimed at a 6-month PFE / AI
internship starting February 2027. It must be on GitHub as soon as possible and add three skills his
CV lacks: vision-language models (VLMs), LoRA fine-tuning of a small open vision model, and strict
evaluation on public chart benchmarks with a baseline first and every improvement shown as a delta.

Product: give it a PDF; it finds each chart, extracts the data behind it as a table, writes a short
spoken-style summary ("sales rose steadily until March, then fell 40%"), and lets the reader ask
follow-up questions. Output is built for blind and low-vision readers (screen readers first).

## Goals

1. Reproducible evaluation harness: ChartQA (relaxed accuracy, 5% numeric tolerance, the standard
   metric) and chart-to-table (RMS-F1 from the DePlot paper) on fixed, seeded subsets.
2. Baseline numbers from a small open VLM, zero-shot, before any training.
3. LoRA fine-tune of that model on Kaggle/Colab free GPUs; same harness, reported delta.
4. PDF pipeline: find charts → table → spoken summary → follow-up Q&A.
5. Accessible output: semantic HTML (real `<table>` with `<caption>`, `scope`, headings, alt text),
   readable by NVDA / JAWS / VoiceOver; plain-text/Markdown export.

## Non-goals (for now)

- Audio/TTS (later milestone; screen readers already speak the HTML).
- Live hosted demo with GPU. Showcase page with pre-computed PDFs comes later.
- Training a chart detector; scanned-PDF OCR.

## Anti-goals

- Numbers that are not reproducible from a command in the repo, or cherry-picked subsets.
- Committing secrets (Gemini key lives in `.env`, git-ignored).
- An "accessible" output that is actually an image or a div soup.

## Constraints

- Windows + PowerShell 5 (no `&&` in docs/commands); Python 3.10 locally.
- Local GPU: GTX 1650, 4 GB. Training only on Kaggle (T4/P100, free hours) or Colab.
- Gemini free API is optional and quota-limited: never required, never the thing being measured.
- New dependencies need the owner's approval before they are added.
- Owner pushes; agents never push.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| A. Open small VLM is the core (extraction, summary, Q&A); Gemini optional | Fully reproducible, fine-tuning matters to the product; summaries a bit weaker | **Chosen** *(call)* |
| B. Gemini does everything, open model only for eval | Better text fast; quota, privacy, and the fine-tune is decorative | Rejected |
| C. Classic pipeline (DePlot / MatCha + rules) | Cheap, but no modern VLM / LoRA story | Used only as an extra baseline row if time allows |

## Decisions *(calls)*

- **Model:** `Qwen/Qwen3-VL-2B-Instruct` (fits a T4 with 4-bit LoRA; inference possible on the 1650
  in 4-bit). Fallback: `HuggingFaceTB/SmolVLM2-2.2B-Instruct`.
- **Data:** ChartQA from the Hugging Face Hub (`HuggingFaceM4/ChartQA`), test split, seeded subset
  of 500 for fast runs plus the full test split for reported numbers. Chart-to-table target: ChartQA
  data tables (fallback: PlotQA subset).
- **Model interface:** one `ChartModel` protocol (`answer(image, question)`, `to_table(image)`,
  `summarize(image, table)`), with backends: `fake` (tests), `hf` (transformers), `gemini` (optional).
- **Eval outputs:** each run writes `results/<run_id>/predictions.jsonl` + `metrics.json` with model id,
  adapter id, prompt version, subset seed and git commit. A script builds the README results table
  from these files only.
- **Resumable runs:** predictions are appended per example, so a crashed / quota-limited run resumes.
- **PDF:** PyMuPDF renders pages and extracts embedded images; v1 chart finding = candidate regions
  (embedded images + rendered page) classified by the VLM as chart / not chart.
- **Interface:** CLI first (`chartreader eval`, `chartreader read file.pdf`), writing an accessible
  HTML report. Small FastAPI/Streamlit app later.
- **Package layout:** `src/chartreader/` (`metrics.py`, `data.py`, `models/`, `eval.py`, `pdf.py`,
  `report.py`, `cli.py`), `tests/`, `notebooks/` (Kaggle baseline + LoRA), `results/`.
- **Tests:** pytest; metrics and report are unit-tested; models via the `fake` backend; CI on GitHub
  Actions runs tests without a GPU.

## Milestones (each leaves the repo finished and honest)

1. **Eval + baseline**: harness, metrics, fake backend, HF backend, Kaggle notebook, baseline table in README.
2. **PDF pipeline**: chart finding, table, spoken summary, accessible HTML report.
3. **LoRA**: training notebook, adapter on the Hub, re-run eval, delta in README.
4. **Q&A + extras**: follow-up questions in the CLI/app, optional Gemini row, audio, showcase page.

## Left to the builder

Prompt wording, batch sizes, exact LoRA hyperparameters, HTML styling (must stay accessible).
