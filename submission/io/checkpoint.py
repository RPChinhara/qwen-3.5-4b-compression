"""Serialization and durable experiment-artifact management."""

from __future__ import annotations

from datetime import UTC, datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping
from uuid import uuid4

import torch
from tqdm.auto import tqdm

from ..compression.base import CompressionResult
from ..compression.utils import ProjectSettings, get_logger
from ..calibration.hooks import CalibrationStatistics
from .evaluation import (
    copy_results,
    load_results,
    update_metadata,
    evaluation_score,
)


LOGGER = get_logger("io.checkpoint")


def create_run_id() -> str:
    """Create a sortable identifier for one compression/restoration cycle."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}-{uuid4().hex}"


def build_metadata(
    *,
    model_name: str,
    result: CompressionResult,
    settings: ProjectSettings,
    run_id: str,
    calibration: CalibrationStatistics | None = None,
    calibration_cache_hit: bool = False,
    runtime_seconds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build reproducible experiment metadata."""

    statistics = result.statistics

    calibration_info: dict[str, Any] = {
        "dataset": settings.calibration.dataset,
        "split": settings.calibration.split,
        "requested_samples": settings.calibration.samples,
        "max_length": settings.calibration.max_length,
        "seed": settings.calibration.seed,
        "cache_hit": calibration_cache_hit,
        "collected_samples": 0,
        "linear_layers": 0,
        "tokens_processed": 0,
    }

    if calibration is not None:

        calibration_info["collected_samples"] = calibration.sample_count

        calibration_info["linear_layers"] = len(
            calibration.module_statistics
        )

        calibration_info["tokens_processed"] = sum(
            module.token_count
            for module in calibration.module_statistics.values()
        )

    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),

        "run_id": run_id,

        "base_model": model_name,

        "compression_method": "magnitude_pruning",

        "compression_parameters": {
            "sparsity": settings.magnitude.sparsity,
            "min_tensor_ndim": settings.magnitude.min_tensor_ndim,
        },

        "sparsity": {
            "requested": settings.magnitude.sparsity,
            "achieved": statistics.achieved_sparsity,
            "prunable_parameters": statistics.prunable_parameters,
            "zero_parameters": statistics.zero_parameters,
            "newly_pruned_parameters": statistics.newly_pruned_parameters,
        },

        "checkpoint_size_bytes": None,

        "parameter_count": statistics.total_parameters,

        "dtype": settings.model.dtype,

        "calibration": calibration_info,

        "runtime_seconds": dict(runtime_seconds or {}),

        "torch_version": torch.__version__,

        "transformers_version": _package_version("transformers"),

        "git_commit": _git_commit(settings.project_root),

        "evaluation": {},
    }

    return metadata


def save_compressed_checkpoint(
    payload: Mapping[str, Any], output_path: str | Path
) -> int:
    """Save a checkpoint and return its final on-disk size in bytes."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = dict(payload)
    metadata = serialized.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Compressed checkpoint payload must include metadata")

    previous_size: int | None = None
    with tqdm(desc="Serializing checkpoint", total=1, unit="checkpoint", disable=not sys.stderr.isatty()) as progress:
        while True:
            torch.save(serialized, destination)
            current_size = destination.stat().st_size
            metadata["checkpoint_size_bytes"] = current_size
            if current_size == previous_size:
                progress.update(1)
                LOGGER.debug("Serialized checkpoint size: %d bytes", current_size)
                return current_size
            previous_size = current_size


def load_compressed_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load and validate a checkpoint written by the magnitude recipe."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Compressed checkpoint must be a dictionary payload")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Compressed checkpoint is missing a state_dict mapping")
    if not all(isinstance(tensor, torch.Tensor) for tensor in state_dict.values()):
        raise ValueError("Compressed checkpoint state_dict contains a non-tensor value")
    return payload


class RunStorage:
    """Maintain the latest, best, and bounded archive experiment directories."""

    def __init__(self, settings: ProjectSettings) -> None:
        self.settings = settings
        self.latest_dir = self.settings.latest_path
        

    def begin_run(self) -> str:
        """Archive the previous latest run and initialise storage for a new one."""
        self._archive_latest_if_present()
        latest = self.settings.latest_path
        latest.mkdir(parents=True, exist_ok=True)
        (latest / self.settings.storage.compressed_directory).mkdir(exist_ok=True)
        (latest / self.settings.storage.restored_directory).mkdir(exist_ok=True)
        (latest / "evaluation").mkdir(exist_ok=True)
        return create_run_id()

    def persist_compressed(
        self,
        checkpoint_path: str | Path,
        metadata: Mapping[str, Any],
    ) -> None:
        """Copy the evaluator checkpoint and metadata into ``models/latest``."""
        source = Path(checkpoint_path)
        if not source.is_file():
            raise FileNotFoundError(f"Compressed checkpoint not found: {source}")
        latest = self.settings.latest_path
        compressed = latest / self.settings.storage.compressed_directory
        compressed.mkdir(parents=True, exist_ok=True)
        destination = compressed / self.settings.storage.checkpoint_filename
        shutil.copy2(source, destination)
        self._write_metadata(latest, metadata)
        shutil.copy2(
            self.settings.config_path,
            latest / self.settings.storage.config_filename,
        )
        LOGGER.info("Saved permanent compressed checkpoint: %s", destination)

    def persist_restored(
        self,
        restored_path: str | Path,
        metadata: dict[str, Any],
    ) -> None:
        """Copy the restored HF directory, then update metadata and best model."""
        source = Path(restored_path)
        if not source.is_dir():
            raise FileNotFoundError(f"Restored Hugging Face directory not found: {source}")
        latest = self.settings.latest_path
        destination = latest / self.settings.storage.restored_directory
        self._replace_directory(source, destination)
        self._write_metadata(latest, metadata)
        LOGGER.info("Saved permanent restored checkpoint: %s", destination)

    def record_evaluation(
        self,
        results_directory: str | Path,
    ) -> None:
        """
        Persist evaluation artifacts, update metadata and refresh the best model.
        """

        evaluation_dir = self.latest_dir / "evaluation"

        copy_results(
            results_directory,
            evaluation_dir,
        )

        metadata_path = self.latest_dir / "metadata.json"

        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)

        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        results = load_results(results_directory)

        metadata = update_metadata(
            metadata,
            results,
        )

        self._write_metadata(
            self.latest_dir,
            metadata,
        )

        LOGGER.info("Updated metadata with evaluation results.")

        self._update_best_from_evaluation(metadata)

    def update_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Update latest metadata without recopying a large checkpoint."""
        self._write_metadata(self.settings.latest_path, metadata)

    def _archive_latest_if_present(self) -> None:
        latest = self.settings.latest_path
        metadata = latest / self.settings.storage.metadata_filename
        if not metadata.is_file():
            return

        archive_root = self.settings.archive_path
        archive_root.mkdir(parents=True, exist_ok=True)
        archive_destination = archive_root / create_run_id()
        shutil.copytree(latest, archive_destination)
        shutil.rmtree(latest)
        LOGGER.info("Archived previous latest run: %s", archive_destination)
        self._trim_archives(archive_root)

    def _trim_archives(self, archive_root: Path) -> None:
        archives = sorted(
            (path for path in archive_root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        )
        for obsolete in archives[self.settings.storage.archive_keep :]:
            shutil.rmtree(obsolete)
            LOGGER.info("Removed old archive: %s", obsolete)

    def _update_best_from_evaluation(
        self,
        candidate_metadata: dict,
    ) -> None:
        """
        Replace the current best experiment if the evaluation score improves.
        """

        candidate_score = evaluation_score(candidate_metadata)

        if candidate_score is None:
            LOGGER.warning(
                "Candidate run has no evaluation score; "
                "best model not updated."
            )
            return

        best_metadata_path = (
            self.settings.best_path
            / self.settings.storage.metadata_filename
        )

        if not best_metadata_path.exists():
            LOGGER.info("No previous best model found.")
            self._replace_best()
            return

        with best_metadata_path.open("r", encoding="utf-8") as file:
            best_metadata = json.load(file)

        best_score = evaluation_score(best_metadata)

        if best_score is None or candidate_score > best_score:
            LOGGER.info(
                "New best model %.4f > %.4f",
                candidate_score,
                best_score if best_score is not None else float("-inf"),
            )
            self._replace_best()
        else:
            LOGGER.info(
                "Best model unchanged (%.4f >= %.4f)",
                best_score,
                candidate_score,
            )

    def _write_metadata(self, directory: Path, metadata: Mapping[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / self.settings.storage.metadata_filename
        with destination.open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2, sort_keys=True)
            metadata_file.write("\n")

    def _read_metadata(self, directory: Path) -> dict[str, Any] | None:
        path = directory / self.settings.storage.metadata_filename
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8") as metadata_file:
            raw = json.load(metadata_file)
        if not isinstance(raw, dict):
            raise ValueError(f"Best metadata at {path} must be a JSON object")
        return raw

    def _replace_best(self) -> None:
        self._replace_directory(
            self.settings.latest_path,
            self.settings.best_path,
        )

        LOGGER.info(
            "Updated best experiment: %s",
            self.settings.best_path,
        )

    @staticmethod
    def _replace_directory(source: Path, destination: Path) -> None:
        if source.resolve() == destination.resolve():
            return
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)


def _package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None
