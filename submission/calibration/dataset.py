"""Load reproducible text samples for calibration-capable recipe steps."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def load_calibration_texts(
    dataset_name: str | None,
    split: str | None,
    text_field: str | None,
    num_samples: int,
) -> list[str]:
    """Load a bounded list of non-empty text examples from a HF dataset.

    Passing ``None`` for the dataset or zero samples deliberately returns an
    empty list, which records that the current recipe does not calibrate.
    """
    if dataset_name is None or num_samples == 0:
        return []
    if split is None or text_field is None:
        raise ValueError("split and text_field are required when calibration is enabled")
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")

    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split)
    texts: list[str] = []
    for row in dataset:
        value = _extract_text(row, text_field)
        if value:
            texts.append(value)
        if len(texts) == num_samples:
            break
    return texts


def _extract_text(row: Any, text_field: str) -> str | None:
    """Normalise a configured dataset column into one text sample."""
    if not isinstance(row, dict):
        raise ValueError("Calibration dataset rows must be dictionaries")
    value = row.get(text_field)
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        strings = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return "\n".join(strings) or None
    return None
