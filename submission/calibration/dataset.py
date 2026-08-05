"""Calibration sample loading and durable activation-statistic caching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from tqdm.auto import tqdm

from ..compression.utils import CalibrationSettings, get_logger
from .hooks import CalibrationStatistics


LOGGER = get_logger("calibration.dataset")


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
            f"__seed-{self.seed}__{self.digest}.json"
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


def cache_path(cache_directory: Path, key: CalibrationCacheKey) -> Path:
    """Return the cache location for a calibration configuration."""
    return cache_directory / key.filename()


def load_cached_statistics(
    cache_directory: Path,
    key: CalibrationCacheKey,
) -> CalibrationStatistics | None:
    """Load matching cached statistics, or return ``None`` for a cache miss."""
    path = cache_path(cache_directory, key)
    if not path.is_file():
        LOGGER.warning("Calibration cache miss: %s", path.name)
        return None
    try:
        with path.open("r", encoding="utf-8") as cache_file:
            payload = json.load(cache_file)
        if payload.get("cache_key") != asdict(key):
            LOGGER.warning("Calibration cache configuration mismatch: %s", path.name)
            return None
        statistics = CalibrationStatistics.from_dict(payload["statistics"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        LOGGER.warning("Ignoring invalid calibration cache %s: %s", path.name, error)
        return None
    LOGGER.info("Loaded calibration cache: %s", path.name)
    return statistics


def save_cached_statistics(
    cache_directory: Path,
    key: CalibrationCacheKey,
    statistics: CalibrationStatistics,
) -> Path:
    """Persist activation statistics for the exact calibration configuration."""
    cache_directory.mkdir(parents=True, exist_ok=True)
    path = cache_path(cache_directory, key)
    payload = {"cache_key": asdict(key), "statistics": statistics.to_dict()}
    with path.open("w", encoding="utf-8") as cache_file:
        json.dump(payload, cache_file, indent=2, sort_keys=True)
        cache_file.write("\n")
    LOGGER.info("Saved calibration cache: %s", path)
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
