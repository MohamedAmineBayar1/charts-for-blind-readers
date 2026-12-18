"""Tests for the DePlot RMS-F1 chart-to-table metric."""

import pytest

from chartreader.table import Table
from chartreader.table_metrics import mean_rms, rms_scores

TARGET = Table(
    ("country", "2010", "2011"),
    (("Brazil", "10", "20"), ("Chile", "30", "40")),
)


def test_identical_tables_score_1():
    assert rms_scores(TARGET, TARGET) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_empty_prediction_scores_0():
    """The reference gives an empty prediction precision 1 but recall and F1 0."""
    scores = rms_scores(Table((), ()), TARGET)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 0.0
    assert scores["f1"] == 0.0


def test_close_numbers_partial_credit():
    target = Table(("year", "value"), (("2010", "100"),))
    prediction = Table(("year", "value"), (("2010", "105"),))
    scores = rms_scores(prediction, target)
    assert scores["f1"] == pytest.approx(0.95)
    assert 0.0 < scores["f1"] < 1.0


def test_transposed_table_still_matches():
    """The reference re-parses the prediction transposed and keeps the best F1."""
    prediction = Table(
        ("country", "Brazil", "Chile"),
        (("2010", "10", "30"), ("2011", "20", "40")),
    )
    assert rms_scores(prediction, TARGET)["f1"] == 1.0


def test_number_formats_parse():
    target = Table(("year", "value"), (("2010", "1,234"),))
    prediction = Table(("year", "value"), (("2010", "1234"),))
    assert rms_scores(prediction, target)["f1"] == 1.0


def test_percent_sign_mismatch_is_strict_by_default():
    """The reference reads '46%' as 0.46, so a correct '46' scores 0 unless percent is ignored."""
    target = Table(("country", "yes"), (("Spain", "46%"),))
    prediction = Table(("country", "yes"), (("Spain", "46"),))
    assert rms_scores(prediction, target)["f1"] == 0.0
    assert rms_scores(prediction, target, ignore_percent=True)["f1"] == 1.0


def test_ignore_percent_keeps_other_errors():
    target = Table(("country", "yes"), (("Spain", "46%"),))
    prediction = Table(("country", "yes"), (("Spain", "80"),))
    assert rms_scores(prediction, target, ignore_percent=True)["f1"] == 0.0


def test_mean_rms_averages_scores():
    scores = [
        {"precision": 1.0, "recall": 1.0, "f1": 1.0},
        {"precision": 0.5, "recall": 0.25, "f1": 0.0},
    ]
    assert mean_rms(scores) == {"precision": 0.75, "recall": 0.625, "f1": 0.5}


def test_mean_rms_of_nothing_is_zero():
    assert mean_rms([]) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
