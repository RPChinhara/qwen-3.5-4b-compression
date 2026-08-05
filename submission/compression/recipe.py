"""The single evolving compression recipe used by the evaluator entry points."""

from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path

from .magnitude import MagnitudePruner, MagnitudePruningConfig
from .utils import ProjectSettings, configure_logging, load_settings
from ..io.checkpoint import (
    RunStorage,
    build_metadata,
    load_compressed_checkpoint,
    save_compressed_checkpoint,
)
from ..io.hf import HuggingFaceModelIO, release_model


LOGGER = logging.getLogger(__name__)


class CompressionRecipe:
    """Run magnitude pruning now while keeping the public evaluator API stable."""

    def __init__(self, settings: ProjectSettings) -> None:
        self.settings = settings
        self.model_io = HuggingFaceModelIO(settings.model)

    @classmethod
    def from_default_config(
        cls,
        config_path: str | Path | None = None,
    ) -> "CompressionRecipe":
        """Create the recipe using the repository's YAML configuration."""
        settings = load_settings(config_path)
        configure_logging(settings.logging)
        return cls(settings)

    def compress(
        self,
        model_name: str,
        output_path: str | Path,
        sparsity: float | None = None,
    ) -> None:
        """Load a model, apply magnitude pruning, and save evaluator/local artifacts."""
        active_settings = self._settings_for_sparsity(sparsity)
        source_model = model_name or active_settings.model.base_model
        model = self.model_io.load_model(source_model)
        try:
            pruner = MagnitudePruner(
                MagnitudePruningConfig(
                    sparsity=active_settings.magnitude.sparsity,
                    min_tensor_ndim=active_settings.magnitude.min_tensor_ndim,
                )
            )
            result = pruner.compress(model.state_dict())
        finally:
            del model
            release_model()

        storage = RunStorage(active_settings)
        run_id = storage.begin_run()
        metadata = build_metadata(
            model_name=source_model,
            result=result,
            settings=active_settings,
            run_id=run_id,
        )
        payload = {
            "model_name": source_model,
            "state_dict": result.state_dict,
            "metadata": metadata,
        }
        checkpoint_size = save_compressed_checkpoint(payload, output_path)
        metadata["checkpoint_size_bytes"] = checkpoint_size
        storage.persist_compressed(output_path, metadata)
        LOGGER.info(
            "Magnitude pruning complete: requested=%.4f achieved=%.4f",
            active_settings.magnitude.sparsity,
            result.statistics.achieved_sparsity,
        )

    def restore(
        self,
        model_name: str,
        checkpoint_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Restore a compressed state into an evaluator-compatible HF directory."""
        payload = load_compressed_checkpoint(checkpoint_path)
        state_dict = payload["state_dict"]
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("Compressed checkpoint is missing metadata")
        source_model = model_name or self.settings.model.base_model
        model = self.model_io.restore_model(source_model, state_dict)
        try:
            self.model_io.save_model(model, output_path)
        finally:
            del model
            release_model()

        RunStorage(self.settings).persist_restored(output_path, metadata)
        LOGGER.info("Restoration complete: %s", output_path)

    def _settings_for_sparsity(self, sparsity: float | None) -> ProjectSettings:
        """Use the API override while retaining the YAML default when omitted."""
        if sparsity is None:
            return self.settings
        return replace(
            self.settings,
            magnitude=replace(self.settings.magnitude, sparsity=float(sparsity)),
        )
