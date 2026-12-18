"""ChartQA scoring: relaxed accuracy (numeric answers within 5%, text answers exact)."""

from __future__ import annotations

import re
from typing import Iterable, Optional

_CURRENCY = "$€£¥"
_ANSWER_PREFIX = re.compile(r"^(?:the answer is|answer:)\s*", flags=re.IGNORECASE)


def parse_number(s: str) -> Optional[float]:
    """Parse '1,200', '45%', '$3.5' or '-0.25' as a float; return None for non-numbers."""
    value = s.strip().replace(",", "").rstrip("%").lstrip(_CURRENCY).strip()
    try:
        return float(value)
    except ValueError:
        return None


def normalize_prediction(s: str) -> str:
    """Cut verbose model output ('The answer is 45.') down to the answer ('45')."""
    value = _ANSWER_PREFIX.sub("", s.strip())
    return value.rstrip(".").strip()


def relaxed_match(pred: str, target: str, tol: float = 0.05) -> bool:
    """ChartQA relaxed match: numbers within `tol` relative error, text case-insensitive equal."""
    pred = normalize_prediction(pred)
    p, t = parse_number(pred), parse_number(target)
    if p is not None and t is not None:
        if t == 0:
            return p == 0
        return abs(p - t) / abs(t) <= tol
    return pred.casefold() == target.strip().casefold()


def relaxed_accuracy(pairs: Iterable[tuple[str, str]], tol: float = 0.05) -> float:
    """Share of (prediction, target) pairs that match; 0.0 for no pairs."""
    results = [relaxed_match(pred, target, tol) for pred, target in pairs]
    return sum(results) / len(results) if results else 0.0
