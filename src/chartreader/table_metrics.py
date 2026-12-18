"""DePlot RMS-F1 for chart-to-table extraction.

Ported from `table_datapoints_precision_recall_per_point` and its helpers in
google-research/google-research, `deplot/metrics.py`:
https://raw.githubusercontent.com/google-research/google-research/master/deplot/metrics.py
(read 2026-12-18, commit b53e741d3a3c95db4c4346e893f1094a3d7ad599).

The reference's ANLS similarity (`anls_metric` in pix2struct/metrics.py:
https://raw.githubusercontent.com/google-research/pix2struct/main/pix2struct/metrics.py,
read 2026-12-18, commit 6fe25c1dc8151823ee3b479519d8d5948812fee4) is reimplemented
here with an in-module Levenshtein distance.

Reference constants: TEXT_THETA = 0.5 (relative edit distance at or above which
text similarity is 0) and NUMBER_THETA = 0.1 (relative numeric error at or
above which a value pair scores 0). As in the reference, the prediction is also
scored transposed and the orientation with the best F1 is kept. Numbers are
parsed with `chartreader.metrics.parse_number`, so commas, currency signs and
percent signs are understood; a trailing '%' still divides by 100 as in the
reference.
"""

from __future__ import annotations

import itertools
from typing import Iterable

from scipy.optimize import linear_sum_assignment

from chartreader.metrics import parse_number
from chartreader.table import Table

TEXT_THETA = 0.5
NUMBER_THETA = 0.1


def _levenshtein(a: str, b: str) -> int:
    """Return the edit distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def _anls(target: str, prediction: str, theta: float = TEXT_THETA) -> float:
    """Normalized Levenshtein similarity, or 0 when distance reaches `theta`."""
    longest = max(len(target), len(prediction))
    if longest == 0:
        return 1.0
    normalized = _levenshtein(target, prediction) / longest
    return 1.0 - normalized if normalized < theta else 0.0


def _number(text: str) -> float | None:
    """Parse a cell as a number, treating percentages as fractions."""
    value = parse_number(text)
    if value is None:
        return None
    if text.strip().endswith("%"):
        return value / 100.0
    return value


def _relative_distance(target: float, prediction: float, theta: float = 1.0) -> float:
    """Return min(1, |target - prediction| / |target|), 1 at or beyond `theta`."""
    if not target:
        return int(not prediction)
    distance = min(abs((target - prediction) / target), 1)
    return distance if distance < theta else 1


def _transposed(table: Table) -> Table:
    """Transpose a table, exchanging its header row and first column."""
    matrix = [table.header, *table.rows]
    columns = list(itertools.zip_longest(*matrix, fillvalue=""))
    if not columns:
        return Table((), ())
    return Table(tuple(columns[0]), tuple(tuple(column) for column in columns[1:]))


def _datapoints(table: Table) -> dict[str, str]:
    """Map lowercased 'row header column header' keys to lowercased cell values."""
    datapoints: dict[str, str] = {}
    if not table.rows or len(table.header) <= 1:
        return datapoints
    for row in table.rows:
        if not row:
            continue
        for header, cell in zip(table.header[1:], row[1:]):
            datapoints[f"{row[0]} {header}".lower()] = cell.lower()
    return datapoints


def _datapoint_metric(
    target: tuple[str, str],
    prediction: tuple[str, str],
    text_theta: float = TEXT_THETA,
    number_theta: float = NUMBER_THETA,
) -> float:
    """Score one matched (key, value) pair: key similarity times value similarity."""
    key_metric = _anls(target[0], prediction[0], text_theta)
    pred_number = _number(prediction[1])
    target_number = _number(target[1])
    if pred_number is not None and target_number:
        return key_metric * (
            1 - _relative_distance(target_number, pred_number, number_theta)
        )
    if target[1] == prediction[1]:
        return key_metric
    return key_metric * _anls(target[1], prediction[1], text_theta)


def _table_scores(target: Table, prediction: Table) -> tuple[float, float, float]:
    """Return (precision, recall, f1) for one orientation using optimal matching."""
    target_points = list(_datapoints(target).items())
    prediction_points = list(_datapoints(prediction).items())
    if not target_points and not prediction_points:
        return 1.0, 1.0, 1.0
    if not target_points:
        return 0.0, 1.0, 0.0
    if not prediction_points:
        return 1.0, 0.0, 0.0

    cost_matrix = [
        [1 - _anls(target_key, pred_key, TEXT_THETA) for pred_key, _ in prediction_points]
        for target_key, _ in target_points
    ]
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    score = sum(
        _datapoint_metric(
            target_points[row],
            prediction_points[column],
            TEXT_THETA,
            NUMBER_THETA,
        )
        for row, column in zip(row_ind, col_ind)
    )
    if score == 0:
        return 0.0, 0.0, 0.0
    precision = score / len(prediction_points)
    recall = score / len(target_points)
    return precision, recall, 2 * precision * recall / (precision + recall)


def _without_percent(table: Table) -> Table:
    """Return the table with every '%' removed from its header and cells."""
    return Table(
        tuple(cell.replace("%", "") for cell in table.header),
        tuple(tuple(cell.replace("%", "") for cell in row) for row in table.rows),
    )


def rms_scores(pred: Table, target: Table, ignore_percent: bool = False) -> dict[str, float]:
    """Score a predicted table against a target table with DePlot's RMS-F1.

    Returns precision, recall and F1 in [0, 1]. The prediction is tried as
    written and transposed; the orientation with the higher F1 is returned.

    By default this is the reference metric, which reads '46%' as 0.46, so a
    correct '46' scores 0 against a '46%' target. `ignore_percent=True` removes
    '%' from both tables first: a diagnostic that separates reading the chart
    from copying the target's number format (not part of the published metric).
    """
    if ignore_percent:
        pred = _without_percent(pred)
        target = _without_percent(target)
    candidates = [
        _table_scores(target, _transposed(pred)),
        _table_scores(target, pred),
    ]
    precision, recall, f1 = max(candidates, key=lambda scores: scores[2])
    return {"precision": precision, "recall": recall, "f1": f1}


def mean_rms(scores: Iterable[dict]) -> dict[str, float]:
    """Average precision, recall and F1 over per-example score dicts; 0.0 if empty."""
    items = list(scores)
    if not items:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        key: sum(item[key] for item in items) / len(items)
        for key in ("precision", "recall", "f1")
    }
