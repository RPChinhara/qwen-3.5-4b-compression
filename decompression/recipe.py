"""Decompression-only recipe logic."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import shutil
from typing import Any, cast

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedModel
from huggingface_hub import snapshot_download
from urllib.parse import urlparse

from compression.io.hf import HuggingFaceModelIO, release_model
from compression.io.checkpoint import (
    RunStorage,
    load_sparsegpt_checkpoint,
    save_sparsegpt_checkpoint,
    load_compressed_checkpoint,
    save_compressed_checkpoint,
    reconstruct_state_dict,
)
from compression.utils import PhaseTimer, get_logger
from compression.sparse_storage import (
    load_sparse_gptq_checkpoint,
    reconstruct_state_dict,
    save_sparse_gptq_checkpoint,
)
from compression.embedding import quantize_embedding_int4
from compression.gptq import dequantize_to_bf16, load_quantized_model
from compression.calibration.dataset import (
    CalibrationCacheKey,
    load_cached_statistics,
    load_calibration_dataset,
    save_cached_statistics,
)
from compression.calibration.hooks import ActivationRecorder, CalibrationStatistics
from compression.base import CompressionArtifact, CompressionContext, PruningStatistics
from compression.utils import ProjectSettings, configure_logging, get_logger, load_settings
from compression.recovery.stage import SparseRecoveryStage
from compression.recovery.transfer_learning import TransferLearningStage

LOGGER = get_logger("decompression.recipe")


class DecompressionRecipe:
    """Handle decompression of compressed checkpoints."""

    def __init__(self, settings: ProjectSettings) -> None:
        self.settings = settings
        self.model_io = HuggingFaceModelIO(settings.model)

    @classmethod
    def from_default_config(
        cls,
        config_path: str | Path | None = None,
    ) -> "DecompressionRecipe":
        """Create the recipe using the repository's YAML configuration."""
        settings = load_settings(config_path)
        configure_logging(settings.logging)
        return cls(settings)

    def restore(
        self,
        model_name: str,
        checkpoint_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Restore compressed checkpoint into a dense BF16 HF directory."""

        source_model = (
            model_name
            or self.settings.model.base_model
        )

        storage = RunStorage(
            self.settings
        )

        checkpoint_path = Path(
            checkpoint_path
        )

        # ---------------------------------------------------------
        # Custom 2:4 + GPTQ format
        # ---------------------------------------------------------
        try:
            payload = load_sparse_gptq_checkpoint(
                checkpoint_path
            )

        except Exception:
            payload = None

        if payload is not None:

            state_dict = reconstruct_state_dict(
                payload
            )

            metadata = payload.get(
                "metadata"
            )

            if not isinstance(
                metadata,
                dict,
            ):
                raise ValueError(
                    "Sparse GPTQ checkpoint is "
                    "missing metadata."
                )

            model = self.model_io.restore_multimodal_model(
                checkpoint_path,
                state_dict,
            )

            try:
                self.model_io.save_model(
                    model,
                    output_path,
                )

                _copy_tokenizer(
                    checkpoint_path,
                    output_path,
                )

                _copy_processor_assets(
                    checkpoint_path,
                    output_path,
                )
            finally:
                del model
                release_model()

            storage.persist_restored(
                output_path,
                metadata,
            )

            LOGGER.info(
                "2:4 GPTQ restoration complete: %s",
                output_path,
            )

            return

        # ---------------------------------------------------------
        # Existing dense GPTQ format
        # ---------------------------------------------------------
        if self.settings.gptq.enabled:

            checkpoint_directory = Path(
                checkpoint_path
            )

            if not checkpoint_directory.is_dir():
                raise ValueError(
                    "GPTQ restoration expects "
                    "checkpoint_path to be a directory."
                )

            # metadata_path = (
            #     checkpoint_directory
            #     / self.settings.storage.metadata_filename
            # )

            # if not metadata_path.is_file():
            #     metadata_path = (
            #         self.settings.latest_path
            #         / self.settings.storage.metadata_filename
            #     )

            # if not metadata_path.is_file():
            #     raise FileNotFoundError(
            #         "GPTQ checkpoint metadata not found: "
            #         f"{checkpoint_directory}"
            #     )

            # with metadata_path.open(
            #     "r",
            #     encoding="utf-8",
            # ) as file:
            #     metadata = json.load(file)

            quantized_model = load_quantized_model(
                checkpoint_directory,
                self.settings,
            )

            try:
                # 1. Dequantize GPTQ checkpoint back to dense BF16
                dense_model = dequantize_to_bf16(
                    cast(
                        torch.nn.Module,
                        quantized_model.model,
                    )
                )

                # 2. Extract the dequantized text-model weights
                dense_state_dict = dict(dense_model.state_dict())

                # 3. Reconstruct the ORIGINAL Qwen3.5 multimodal architecture
                #
                # This reads:
                #   checkpoint_directory/original_config.json
                #
                # It does NOT need the original model path.
                model = self.model_io.restore_multimodal_model(
                    checkpoint_directory,
                    dense_state_dict,
                )

                # 4. Save the reconstructed multimodal HF model
                self.model_io.save_model(
                    model,
                    output_path,
                )

                _copy_tokenizer(
                    checkpoint_path,
                    output_path,
                )

                _copy_processor_assets(
                    checkpoint_path,
                    output_path,
                )

            finally:
                if "model" in locals():
                    del model

                if "dense_model" in locals():
                    del dense_model

                del quantized_model
                release_model()

            # storage.persist_restored(
            #     output_path,
            #     metadata,
            # )

            LOGGER.info(
                "GPTQ dequantization and restoration complete: %s",
                output_path,
            )

            return

        # ---------------------------------------------------------
        # Existing dense serialized format
        # ---------------------------------------------------------
        payload = load_compressed_checkpoint(
            checkpoint_path
        )

        state_dict = payload[
            "state_dict"
        ]

        metadata = payload.get(
            "metadata"
        )

        if not isinstance(
            metadata,
            dict,
        ):
            raise ValueError(
                "Compressed checkpoint is missing metadata."
            )

        model = self.model_io.restore_multimodal_model(
            checkpoint_path,
            state_dict,
        )

        try:
            self.model_io.save_model(
                model,
                output_path,
            )

            _copy_tokenizer(
                checkpoint_path,
                output_path,
            )

            _copy_processor_assets(
                checkpoint_path,
                output_path,
            )
        finally:
            del model
            release_model()

        storage.persist_restored(
            output_path,
            metadata,
        )

        LOGGER.info(
            "Restoration complete: %s",
            output_path,
        )

    def _copy_tokenizer(
        self,
        source_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Copy tokenizer assets from a checkpoint into the restored directory."""
        source = Path(source_path)
        destination = Path(output_path)

        destination.mkdir(parents=True, exist_ok=True)

        tokenizer_markers = (
            "tokenizer",
            "special_tokens",
            "added_tokens",
            "chat_template",
        )

        copied = []

        for source_file in source.iterdir():
            if not source_file.is_file():
                continue

            name = source_file.name.lower()

            if any(marker in name for marker in tokenizer_markers):
                destination_file = destination / source_file.name
                destination_file.write_bytes(source_file.read_bytes())
                copied.append(source_file.name)

        if not copied:
            raise FileNotFoundError(
                f"No tokenizer assets found in checkpoint: {source}"
            )

        LOGGER.info(
            "Copied tokenizer assets: %s",
            ", ".join(sorted(copied)),
        )

    def _copy_processor_assets(
        self,
        source_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Copy multimodal processor/image-processor assets."""
        source = Path(source_path)
        destination = Path(output_path)

        destination.mkdir(parents=True, exist_ok=True)

        processor_markers = (
            "preprocessor_config.json",
            "processor_config.json",
            "chat_template.json",
            "chat_template.jinja",
        )

        copied = []

        for filename in processor_markers:
            source_file = source / filename

            if source_file.is_file():
                destination_file = destination / filename
                shutil.copy2(source_file, destination_file)
                copied.append(filename)

        if copied:
            LOGGER.info(
                "Copied processor assets: %s",
                ", ".join(copied),
            )
        else:
            LOGGER.warning(
                "No processor assets found in: %s",
                source,
        )

    def _copy_original_model_config(
        self,
        source_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Store the original HF architecture config inside the compressed checkpoint."""
        source = Path(source_path) / "config.json"
        destination = Path(output_path) / "original_config.json"

        if not source.is_file():
            raise FileNotFoundError(
                f"Model config not found: {source}"
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(source, destination)

        LOGGER.info(
            "Copied original model config: %s -> %s",
            source,
            destination,
        )