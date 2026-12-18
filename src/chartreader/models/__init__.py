"""Chart model backends behind one `ChartModel` interface."""

from __future__ import annotations

from typing import Any

from chartreader.models.base import (
    CHARTCHECK_PROMPT_VERSION,
    PROMPT_VERSION,
    SUMMARY_PROMPT_VERSION,
    TABLE_PROMPT_VERSION,
    ChartModel,
    chartcheck_prompt,
    is_chart_reply,
    qa_prompt,
    summary_prompt,
    table_prompt,
)
from chartreader.models.fake import FakeModel

__all__ = [
    "ChartModel",
    "CHARTCHECK_PROMPT_VERSION",
    "PROMPT_VERSION",
    "SUMMARY_PROMPT_VERSION",
    "TABLE_PROMPT_VERSION",
    "chartcheck_prompt",
    "is_chart_reply",
    "qa_prompt",
    "summary_prompt",
    "table_prompt",
    "FakeModel",
    "get_model",
]


def get_model(name: str, **kwargs: Any) -> ChartModel:
    """Build a backend by name: 'fake' (tests) or 'hf' (Transformers, needs the hf extra)."""
    if name == "fake":
        return FakeModel(**kwargs)
    if name == "hf":
        from chartreader.models.hf import HFModel

        return HFModel(**kwargs)
    raise ValueError(f"Unknown model backend: {name!r} (expected 'fake' or 'hf')")
