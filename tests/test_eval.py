"""Tests for the resumable eval runner."""

import json

import pytest
from PIL import Image

from chartreader.data import ChartQAExample
from chartreader.eval import run_eval
from chartreader.models import FakeModel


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
