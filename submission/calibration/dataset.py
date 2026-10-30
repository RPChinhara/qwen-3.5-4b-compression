"""Calibration sample loading and durable activation-statistic caching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

from tqdm.auto import tqdm
import torch


from ..compression.utils import CalibrationSettings, get_logger
from .hooks import CalibrationStatistics


LOGGER = get_logger("calibration.dataset")

# NuminaMath placeholders in the answer column.
NON_ANSWERS = {"proof", "notfound", "none", "null"}


@dataclass(frozen=True)
class CalibrationDataset:
    """Text samples selected reproducibly for one calibration run."""

    samples: tuple[str, ...]
    source_size: int | None


@dataclass(frozen=True)
class CalibrationCacheKey:
    """All configuration values that determine cached activation statistics."""

    model_name: str
    dataset: str
    split: str
    samples: int
    max_length: int
    seed: int

    @property
    def digest(self) -> str:
        """Return a stable digest for cache validation."""
        encoded = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def filename(self) -> str:
        """Return a descriptive, collision-resistant cache filename."""
        return (
            f"{_slug(self.model_name)}__{_slug(self.dataset)}__{_slug(self.split)}"
            f"__samples-{self.samples}__max-length-{self.max_length}"
            f"__seed-{self.seed}__{self.digest}.pt"
        )


def load_calibration_dataset(settings: CalibrationSettings) -> CalibrationDataset:
    """Load, shuffle, and extract the configured NuminaMath calibration texts."""
    if settings.samples <= 0:
        raise ValueError("calibration.samples must be positive")
    if settings.max_length <= 0:
        raise ValueError("calibration.max_length must be positive")

    from datasets import load_dataset

    LOGGER.info("Loading calibration dataset: %s (%s)", settings.dataset, settings.split)
    try:
        dataset = load_dataset(settings.dataset, split=settings.split)
    except Exception as error:
        LOGGER.error("Failed to load calibration dataset: %s", error)
        raise
    shuffled = dataset.shuffle(seed=settings.seed)
    source_size = len(shuffled) if hasattr(shuffled, "__len__") else None
    target = min(settings.samples, source_size) if source_size is not None else settings.samples
    texts: list[str] = []
    for row in tqdm(shuffled, total=target, desc="Loading calibration", unit="sample"):
        text = _extract_text(row)
        if text:
            texts.append(text)
        if len(texts) == target:
            break
    if not texts:
        raise ValueError("Calibration dataset did not yield any usable text samples")
    LOGGER.info("Loaded %d calibration samples from %d source rows", len(texts), source_size or 0)
    return CalibrationDataset(samples=tuple(texts), source_size=source_size)


def build_chat_prompt(instruction: str, problem: str) -> str:
    """The evaluator's user message for one problem."""
    return f"{instruction}\n\nProblem:\n{problem.strip()}"


def load_chat_calibration_texts(
    settings: CalibrationSettings,
    tokenizer: Any,
) -> tuple[str, ...]:
    """
    Render calibration rows in the shape the evaluator generates.

    Each sample is the eval prompt followed by a complete assistant turn, so
    GPTQ sees the chat markup, ``</think>`` and ``<|im_end|>``. Rows longer
    than ``max_length`` are skipped rather than truncated, which would cut
    those closing tokens off.
    """
    if not settings.chat_instruction:
        raise ValueError("calibration.chat_instruction is required")
    if settings.samples <= 0:
        raise ValueError("calibration.samples must be positive")

    from datasets import load_dataset

    dataset = load_dataset(settings.dataset, split=settings.split)
    texts: list[str] = []

    for row in dataset.shuffle(seed=settings.seed):
        if not _has_chat_fields(row):
            continue

        text = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": build_chat_prompt(
                        settings.chat_instruction,
                        row["problem"],
                    ),
                },
                {
                    "role": "assistant",
                    "reasoning_content": row["solution"].strip(),
                    "content": f"\\boxed{{{row['answer'].strip()}}}",
                },
            ],
            tokenize=False,
        )

        if len(tokenizer(text)["input_ids"]) > settings.max_length:
            continue

        texts.append(text)

        if len(texts) == settings.samples:
            break

    if len(texts) < settings.samples:
        raise ValueError(
            f"Only {len(texts)} of {settings.samples} calibration rows are "
            "usable for chat-format calibration"
        )

    LOGGER.info("Rendered %d chat-format calibration samples", len(texts))
    return tuple(texts)


def _has_chat_fields(row: dict[str, Any]) -> bool:
    """Valid rows with a problem, a written solution and a final answer."""
    if any(
        str(row.get(flag, "yes")).strip().lower() != "yes"
        for flag in ("problem_is_valid", "solution_is_valid")
    ):
        return False

    if not all(
        isinstance(row.get(field), str) and row[field].strip()
        for field in ("problem", "solution", "answer")
    ):
        return False

    return row["answer"].strip().lower() not in NON_ANSWERS


def cache_path(cache_directory: Path, key: CalibrationCacheKey) -> Path:
    """Return the cache location for a calibration configuration."""
    return cache_directory / key.filename()


def load_cached_statistics(
    cache_directory: Path,
    key: CalibrationCacheKey,
) -> CalibrationStatistics | None:
    """Load cached calibration statistics."""

    path = cache_path(cache_directory, key)

    if not path.exists():
        LOGGER.info("Calibration cache miss: %s", path.name)
        return None

    try:
        payload = torch.load(path, weights_only=False, map_location="cpu")

        if payload["cache_key"] != asdict(key):
            LOGGER.warning(
                "Calibration cache configuration mismatch: %s",
                path.name,
            )
            return None

        statistics = payload["statistics"]

        LOGGER.info(
            "Loaded calibration cache: %s",
            path.name,
        )

        return statistics

    except Exception as error:

        LOGGER.warning(
            "Ignoring invalid calibration cache %s: %s",
            path.name,
            error,
        )

        return None


def save_cached_statistics(
    cache_directory: Path,
    key: CalibrationCacheKey,
    statistics: CalibrationStatistics,
) -> Path:
    """Persist calibration statistics."""

    cache_directory.mkdir(parents=True, exist_ok=True)

    path = cache_path(cache_directory, key)

    payload = {
        "cache_key": asdict(key),
        "statistics": statistics,
    }

    torch.save(payload, path)

    LOGGER.info(
        "Saved calibration cache: %s",
        path.name,
    )

    return path


def _extract_text(row: Any) -> str | None:
    """Render common NuminaMath record forms into one inference prompt."""
    if not isinstance(row, dict):
        return None
    messages = row.get("messages")
    if isinstance(messages, list):
        message_text = _render_messages(messages)
        if message_text:
            return message_text
    problem = row.get("problem")
    solution = row.get("solution")
    if isinstance(problem, str) and problem.strip():
        if isinstance(solution, str) and solution.strip():
            return f"Problem:\n{problem.strip()}\n\nSolution:\n{solution.strip()}"
        return problem.strip()
    for value in row.values():
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _render_messages(messages: list[Any]) -> str | None:
    """Render chat messages while tolerating incomplete dataset records."""
    rendered: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            rendered.append(content.strip())
    return "\n\n".join(rendered) or None


def _slug(value: str) -> str:
    """Make a filename-safe identifier while retaining readable provenance."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
