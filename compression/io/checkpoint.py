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

from compression.io.experiments import append_experiment

from ..compression.base import PruningStatistics
from ..compression.utils import ProjectSettings, get_logger
from ..calibration.hooks import CalibrationStatistics
from .evaluation import (
    copy_results,
    load_results,
    update_metadata,
)


LOGGER = get_logger("io.checkpoint")


def create_run_id() -> str:
    """Create a sortable identifier for one compression/restoration cycle."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}-{uuid4().hex}"


def build_metadata(
    *,
    model_name: str,
    statistics: PruningStatistics,
    settings: ProjectSettings,
    run_id: str,
    calibration: CalibrationStatistics | None = None,
    calibration_cache_hit: bool = False,
    runtime_seconds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build reproducible experiment metadata."""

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

        "compression_method": settings.compression.algorithm,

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
    with tqdm(desc="Serializing checkpoint", total=1, unit="checkpoint") as progress:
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


def save_sparsegpt_checkpoint(
    model: torch.nn.Module,
    masks: Mapping[str, torch.Tensor],
    output_dir: str | Path,
    *,
    pruning_statistics: PruningStatistics,
    tokenizer: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """
    Save the BF16 model immediately after SparseGPT and before QAD.

    The checkpoint contains:
      - standard Hugging Face model weights/config
      - tokenizer assets, when provided
      - sparse 2:4 masks
      - checkpoint metadata

    This checkpoint is intended to be reusable as the fixed starting
    point for multiple QAD experiments.
    """
    destination = Path(output_dir)

    if destination.exists():
        raise FileExistsError(
            f"SparseGPT checkpoint already exists: {destination}. "
            "Delete it explicitly before regenerating it."
        )

    destination.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Saving post-SparseGPT model to %s",
        destination,
    )

    # Save the model using the normal Hugging Face format.
    model.save_pretrained(
        destination,
        safe_serialization=True,
    )

    # Save tokenizer/processor assets when supplied.
    if tokenizer is not None:
        tokenizer.save_pretrained(destination)

    # Masks are part of the checkpoint because QAD must preserve
    # the exact SparseGPT 2:4 structure.
    mask_payload = {
        name: mask.detach().cpu()
        for name, mask in masks.items()
    }

    torch.save(
        {
            "masks": mask_payload,
            "pruning_statistics": pruning_statistics,
        },
        destination / "sparsegpt_artifacts.pt",
    )

    checkpoint_metadata = {
        "checkpoint_type": "sparsegpt_bf16",
        "checkpoint_version": 1,
    }

    if metadata is not None:
        checkpoint_metadata.update(dict(metadata))

    with (destination / "checkpoint_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            checkpoint_metadata,
            file,
            indent=2,
            sort_keys=True,
        )
        file.write("\n")

    LOGGER.info(
        "Saved post-SparseGPT checkpoint: %s",
        destination,
    )

    return destination


def load_sparsegpt_checkpoint(
    checkpoint_dir: str | Path,
) -> tuple[
    dict[str, torch.Tensor],
    PruningStatistics,
    dict[str, Any],
]:
    checkpoint_dir = Path(checkpoint_dir)

    artifacts_path = checkpoint_dir / "sparsegpt_artifacts.pt"

    if not artifacts_path.is_file():
        raise FileNotFoundError(
            f"SparseGPT artifacts not found: {artifacts_path}"
        )

    payload = torch.load(
        artifacts_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise ValueError(
            "SparseGPT artifacts must be a dictionary"
        )

    masks = payload.get("masks")
    pruning_statistics = payload.get("pruning_statistics")

    if not isinstance(masks, dict):
        raise ValueError(
            "SparseGPT artifacts are missing masks"
        )

    if not isinstance(
        pruning_statistics,
        PruningStatistics,
    ):
        raise ValueError(
            "SparseGPT artifacts are missing pruning statistics"
        )

    metadata = {}

    metadata_path = checkpoint_dir / "checkpoint_metadata.json"

    if metadata_path.is_file():
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

    return masks, pruning_statistics, metadata


class RunStorage:
    """Maintain the latest experiment directory and its evaluation artifacts."""

    def __init__(self, settings: ProjectSettings) -> None:
        self.settings = settings
        self.latest_dir = self.settings.latest_path
        

    def begin_run(self) -> str:
        """Archive the previous latest run and initialise storage for a new one."""
        if self.latest_dir.exists():
            shutil.rmtree(self.latest_dir)

        self.latest_dir.mkdir(parents=True, exist_ok=True)
        (self.latest_dir / self.settings.storage.compressed_directory).mkdir(exist_ok=True)
        (self.latest_dir / self.settings.storage.restored_directory).mkdir(exist_ok=True)
        (self.latest_dir / "evaluation").mkdir(exist_ok=True)
        return create_run_id()

    def persist_compressed(
        self,
        checkpoint_path: str | Path,
        metadata: Mapping[str, Any],
    ) -> None:
        """Copy the evaluator checkpoint and metadata into ``models/latest``."""
        source = Path(checkpoint_path)
        if not source.exists():
            raise FileNotFoundError(f"Compressed checkpoint not found: {source}")
        compressed = self.latest_dir / self.settings.storage.compressed_directory
        compressed.mkdir(parents=True, exist_ok=True)
        destination = compressed / (
            source.name if source.is_dir() else self.settings.storage.checkpoint_filename
        )
        if source.is_dir():
            self._replace_directory(source, destination)
        else:
            shutil.copy2(source, destination)
        self._write_metadata(self.latest_dir, metadata)
        shutil.copy2(
            self.settings.config_path,
            self.latest_dir / self.settings.storage.config_filename,
        )
        LOGGER.info("Saved permanent compressed checkpoint: %s", destination)

    def persist_restored(
        self,
        restored_path: str | Path,
        metadata: dict[str, Any],
    ) -> None:
        """Copy the restored Hugging Face directory and update metadata."""
        source = Path(restored_path)
        if not source.is_dir():
            raise FileNotFoundError(f"Restored Hugging Face directory not found: {source}")
        destination = self.latest_dir / self.settings.storage.restored_directory
        self._replace_directory(source, destination)
        self._write_metadata(self.latest_dir, metadata)
        LOGGER.info("Saved permanent restored checkpoint: %s", destination)

    def record_evaluation(
        self,
        results_directory: str | Path,
    ) -> None:
        """
        Persist evaluation artifacts and update metadata.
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

        append_experiment(
            metadata,
            self.settings,
        )

        self._write_metadata(
            self.latest_dir,
            metadata,
        )

        LOGGER.info("Saved evaluation results to latest experiment.")

    def update_metadata(self, metadata: Mapping[str, Any]) -> None:
        """Update latest metadata without recopying a large checkpoint."""
        self._write_metadata(self.settings.latest_path, metadata)

    def _write_metadata(self, directory: Path, metadata: Mapping[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / self.settings.storage.metadata_filename
        with destination.open("w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2, sort_keys=True)
            metadata_file.write("\n")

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
