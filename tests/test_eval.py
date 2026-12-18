"""Tests for the resumable eval runner."""

import io
import json

import pytest
from PIL import Image

from chartreader.data import ChartQAExample, ChartTableExample
from chartreader.eval import rescore_table_run, run_eval, run_table_eval
from chartreader.models import FakeModel
from chartreader.table import Table


def _examples(count: int = 3) -> list[ChartQAExample]:
    image = Image.new("RGB", (4, 4))
    return [ChartQAExample(f"test-{i}", image, f"q{i}", str(i)) for i in range(count)]


def _lines(out_dir) -> list[dict]:
    text = (out_dir / "predictions.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


class CountingModel(FakeModel):
    """Fake model that counts calls and can fail on a given question."""

    def __init__(self, fail_on: str = "") -> None:
        super().__init__({"q0": "0", "q1": "1", "q2": "2"})
        self.calls = 0
        self.fail_on = fail_on

    def answer(self, image, question):
        if question == self.fail_on:
            raise RuntimeError("simulated crash")
        self.calls += 1
        return super().answer(image, question)


def test_run_eval_scores_and_writes_files(tmp_path):
    model = FakeModel({"q0": "0", "q1": "1", "q2": "wrong"})
    metrics = run_eval(model, _examples(), tmp_path, split="test", n=3, seed=0)

    assert metrics["relaxed_accuracy"] == pytest.approx(2 / 3)
    assert metrics["n_scored"] == 3
    assert len(_lines(tmp_path)) == 3
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    for key in ("model_id", "adapter_id", "prompt_version", "split", "n", "seed", "git_commit"):
        assert key in saved


def test_run_eval_resumes_without_recomputing(tmp_path):
    with pytest.raises(RuntimeError):
        run_eval(CountingModel(fail_on="q2"), _examples(), tmp_path, split="test", n=3, seed=0)
    assert len(_lines(tmp_path)) == 2

    model = CountingModel()
    metrics = run_eval(model, _examples(), tmp_path, split="test", n=3, seed=0)

    assert model.calls == 1
    assert metrics["n_scored"] == 3


def test_run_eval_tolerates_truncated_last_line(tmp_path):
    run_eval(FakeModel({"q0": "0"}), _examples(1), tmp_path, split="test", n=3, seed=0)
    with (tmp_path / "predictions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"id": "test-1", "pred')

    metrics = run_eval(CountingModel(), _examples(), tmp_path, split="test", n=3, seed=0)

    ids = [record["id"] for record in _lines(tmp_path)]
    assert sorted(ids) == ["test-0", "test-1", "test-2"]
    assert metrics["n_scored"] == 3


def test_run_eval_refuses_mismatched_config(tmp_path):
    run_eval(FakeModel(), _examples(), tmp_path, split="test", n=3, seed=0)
    with pytest.raises(ValueError):
        run_eval(FakeModel(), _examples(), tmp_path, split="test", n=3, seed=1)


def test_run_eval_records_qa_task(tmp_path):
    metrics = run_eval(FakeModel(), _examples(1), tmp_path, split="test", n=3, seed=0)
    saved = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    assert metrics["task"] == "qa"
    assert saved["task"] == "qa"


def _table_examples() -> list[ChartTableExample]:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    png = buffer.getvalue()
    tables = [
        Table(("a", "b"), (("x", "1"),)),
        Table(("c", "d"), (("y", "2"),)),
    ]
    return [ChartTableExample(f"chart-{i}", png, table) for i, table in enumerate(tables)]


class CountingTableModel(FakeModel):
    """Fake model that counts table extractions."""

    def __init__(self, table_text: str) -> None:
        super().__init__(table_text=table_text)
        self.calls = 0

    def to_table(self, image):
        self.calls += 1
        return super().to_table(image)


def test_run_table_eval_scores_and_resumes(tmp_path):
    examples = _table_examples()
    target = examples[0].table

    model = CountingTableModel(target.to_markdown())
    metrics = run_table_eval(model, examples, tmp_path, split="test", n=2, seed=0)

    assert model.calls == 2
    assert metrics["task"] == "table"
    assert metrics["prompt_version"] == "table-v1"
    assert metrics["rms_f1"] == pytest.approx(0.5)
    assert metrics["rms_precision"] == pytest.approx(0.5)
    assert metrics["rms_recall"] == pytest.approx(0.5)
    records = _lines(tmp_path)
    assert [record["prediction"] for record in records] == [target.to_markdown()] * 2
    assert records[0]["target"] == target.to_markdown()
    assert [record["f1"] for record in records] == [1.0, 0.0]
    assert (records[0]["precision"], records[0]["recall"]) == (1.0, 1.0)

    with (tmp_path / "predictions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"id": "chart-2", "pred')
    resumed = CountingTableModel(target.to_markdown())
    again = run_table_eval(resumed, examples, tmp_path, split="test", n=2, seed=0)

    assert resumed.calls == 0
    assert again["n_scored"] == 2
    assert again["rms_f1"] == pytest.approx(0.5)
    assert len(_lines(tmp_path)) == 2


def test_run_table_eval_records_percent_insensitive_f1(tmp_path):
    examples = _table_examples()[:1]
    model = CountingTableModel("| a | b |\n|---|---|\n| x | 1% |")  # target has "1"

    metrics = run_table_eval(model, examples, tmp_path, split="test", n=1, seed=0)

    assert metrics["rms_f1"] == 0.0
    assert metrics["rms_f1_pct_insensitive"] == 1.0
    assert _lines(tmp_path)[0]["f1_pct_insensitive"] == 1.0


def test_rescore_table_run_adds_missing_scores(tmp_path):
    """Runs saved before the percent-insensitive score existed can be rescored offline."""
    config = {
        "model_id": "m", "adapter_id": None, "prompt_version": "table-v1",
        "split": "test", "n": 1, "seed": 0, "task": "table",
    }
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    line = {
        "id": "c1",
        "prediction": "| country | yes |\n|---|---|\n| Spain | 46 |",
        "target": "| country | yes |\n| --- | --- |\n| Spain | 46% |",
        "precision": 0.0, "recall": 0.0, "f1": 0.0,
    }
    (tmp_path / "predictions.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    old_metrics = {**config, "git_commit": "abc1234", "rms_f1": 0.0, "n_scored": 1}
    (tmp_path / "metrics.json").write_text(json.dumps(old_metrics), encoding="utf-8")

    metrics = rescore_table_run(tmp_path)

    assert metrics["rms_f1"] == 0.0
    assert metrics["rms_f1_pct_insensitive"] == 1.0
    assert metrics["git_commit"] == "abc1234"  # the commit that produced the predictions
    assert metrics["n_scored"] == 1
    assert _lines(tmp_path)[0]["f1_pct_insensitive"] == 1.0
