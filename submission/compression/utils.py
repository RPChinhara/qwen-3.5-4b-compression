"""Configuration and logging helpers for the compression recipe."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
from pathlib import Path
from typing import Any

import yaml


LOGGER = logging.getLogger(__name__)


BUILTIN_DEFAULTS: dict[str, dict[str, Any]] = {
    "model": {
        "base_model": "Qwen/Qwen3.5-4B",
        "dtype": "bfloat16",
        "device_map": "auto",
        "trust_remote_code": True,
    },
    "magnitude_pruning": {"sparsity": 0.5, "min_tensor_ndim": 2},
    "storage": {
        "root": "models",
        "latest_directory": "latest",
        "best_directory": "best",
        "archive_directory": "archive",
        "compressed_directory": "compressed",
        "restored_directory": "restored",
        "metadata_filename": "metadata.json",
        "config_filename": "config.yaml",
        "checkpoint_filename": "checkpoint.pt",
        "archive_keep": 5,
        "performance_score_environment_variable": "CS6013_EVALUATION_SCORE",
    },
    "calibration": {
        "dataset": None,
        "split": None,
        "text_field": None,
        "num_samples": 0,
    },
    "logging": {
        "level": "INFO",
        "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    },
}


@dataclass(frozen=True)
class ModelSettings:
    """Hugging Face loading settings."""

    base_model: str
    dtype: str
    device_map: str
    trust_remote_code: bool


@dataclass(frozen=True)
class MagnitudeSettings:
    """Magnitude-pruning settings loaded from YAML."""

    sparsity: float
    min_tensor_ndim: int


@dataclass(frozen=True)
class StorageSettings:
    """Persistent experiment-artifact settings."""

    root: Path
    latest_directory: str
    best_directory: str
    archive_directory: str
    compressed_directory: str
    restored_directory: str
    metadata_filename: str
    config_filename: str
    checkpoint_filename: str
    archive_keep: int
    performance_score_environment_variable: str


@dataclass(frozen=True)
class CalibrationSettings:
    """Calibration provenance retained in run metadata."""

    dataset: str | None
    split: str | None
    text_field: str | None
    num_samples: int


@dataclass(frozen=True)
class LoggingSettings:
    """Application logging settings."""

    level: str
    format: str


@dataclass(frozen=True)
class ProjectSettings:
    """All configuration needed by the present compression recipe."""

    config_path: Path
    project_root: Path
    model: ModelSettings
    magnitude: MagnitudeSettings
    storage: StorageSettings
    calibration: CalibrationSettings
    logging: LoggingSettings

    @property
    def latest_path(self) -> Path:
        """Return the persistent directory for the current experiment."""
        return self.storage.root / self.storage.latest_directory

    @property
    def best_path(self) -> Path:
        """Return the persistent directory for the best scored experiment."""
        return self.storage.root / self.storage.best_directory

    @property
    def archive_path(self) -> Path:
        """Return the directory containing archived experiments."""
        return self.storage.root / self.storage.archive_directory


def default_config_path() -> Path:
    """Locate the configuration shipped with the submission package."""
    return Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_settings(config_path: str | Path | None = None) -> ProjectSettings:
    """Return the cached, centrally resolved recipe configuration.

    YAML values override :data:`BUILTIN_DEFAULTS`; per-run API arguments are
    resolved by :class:`~submission.compression.recipe.CompressionRecipe`.
    """
    path = Path(config_path) if config_path is not None else default_config_path()
    return _load_settings(path.resolve())


@lru_cache(maxsize=None)
def _load_settings(path: Path) -> ProjectSettings:
    """Read one YAML file once per process and construct immutable settings."""
    with path.open("r", encoding="utf-8") as config_file:
        file_values = yaml.safe_load(config_file)
    if file_values is None:
        file_values = {}
    if not isinstance(file_values, dict):
        raise ValueError(f"Configuration at {path} must be a mapping")

    raw = _merge_config(BUILTIN_DEFAULTS, file_values)

    project_root = path.parents[2]
    model_raw = _mapping(raw, "model")
    magnitude_raw = _mapping(raw, "magnitude_pruning")
    storage_raw = _mapping(raw, "storage")
    calibration_raw = _mapping(raw, "calibration")
    logging_raw = _mapping(raw, "logging")
    storage_root = project_root / _string(storage_raw, "root")

    return ProjectSettings(
        config_path=path,
        project_root=project_root,
        model=ModelSettings(
            base_model=_string(model_raw, "base_model"),
            dtype=_string(model_raw, "dtype"),
            device_map=_string(model_raw, "device_map"),
            trust_remote_code=_boolean(model_raw, "trust_remote_code"),
        ),
        magnitude=MagnitudeSettings(
            sparsity=_number(magnitude_raw, "sparsity"),
            min_tensor_ndim=_integer(magnitude_raw, "min_tensor_ndim"),
        ),
        storage=StorageSettings(
            root=storage_root,
            latest_directory=_string(storage_raw, "latest_directory"),
            best_directory=_string(storage_raw, "best_directory"),
            archive_directory=_string(storage_raw, "archive_directory"),
            compressed_directory=_string(storage_raw, "compressed_directory"),
            restored_directory=_string(storage_raw, "restored_directory"),
            metadata_filename=_string(storage_raw, "metadata_filename"),
            config_filename=_string(storage_raw, "config_filename"),
            checkpoint_filename=_string(storage_raw, "checkpoint_filename"),
            archive_keep=_integer(storage_raw, "archive_keep"),
            performance_score_environment_variable=_string(
                storage_raw, "performance_score_environment_variable"
            ),
        ),
        calibration=CalibrationSettings(
            dataset=_optional_string(calibration_raw, "dataset"),
            split=_optional_string(calibration_raw, "split"),
            text_field=_optional_string(calibration_raw, "text_field"),
            num_samples=_integer(calibration_raw, "num_samples"),
        ),
        logging=LoggingSettings(
            level=_string(logging_raw, "level"),
            format=_string(logging_raw, "format"),
        ),
    )


def _merge_config(
    defaults: dict[str, dict[str, Any]],
    overrides: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Merge YAML sections over the centralized built-in defaults."""
    merged = {section: values.copy() for section, values in defaults.items()}
    for section, values in overrides.items():
        if section not in merged:
            raise ValueError(f"Unsupported configuration section: '{section}'")
        if not isinstance(values, dict):
            raise ValueError(f"Configuration key '{section}' must be a mapping")
        merged[section].update(values)
    return merged


def configure_logging(settings: LoggingSettings) -> None:
    """Configure recipe logging without replacing an evaluator's handlers."""
    level = getattr(logging, settings.level.upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Unsupported log level: {settings.level}")
    logging.basicConfig(level=level, format=settings.format)


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration key '{key}' must be a mapping")
    return value


def _string(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Configuration key '{key}' must be a non-empty string")
    return value


def _optional_string(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"Configuration key '{key}' must be a string or null")
    return value


def _boolean(raw: dict[str, Any], key: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"Configuration key '{key}' must be a boolean")
    return value


def _integer(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"Configuration key '{key}' must be an integer")
    return value


def _number(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Configuration key '{key}' must be numeric")
    return float(value)
