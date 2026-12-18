"""Chart model backends behind one `ChartModel` interface."""

from __future__ import annotations

from typing import Any

from chartreader.models.base import PROMPT_VERSION, ChartModel, qa_prompt
from chartreader.models.fake import FakeModel

__all__ = ["ChartModel", "PROMPT_VERSION", "qa_prompt", "FakeModel", "get_model"]


def get_model(name: str, **kwargs: Any) -> ChartModel:
    """Build a backend by name: 'fake' (tests) or 'hf' (Transformers, needs the hf extra)."""
    if name == "fake":
        return FakeModel(**kwargs)
    if name == "hf":
        from chartreader.models.hf import HFModel

        return HFModel(**kwargs)
    raise ValueError(f"Unknown model backend: {name!r} (expected 'fake' or 'hf')")
