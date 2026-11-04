"""The single evolving compression recipe used by the evaluator entry points."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import shutil
from typing import cast

import torch
from transformers import AutoTokenizer, PreTrainedModel
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


from submission.compression.base import CompressionArtifact, CompressionContext
from submission.recovery.qat import QATStage
from submission.recovery.transfer_learning import TransferLearningStage

from .gptq import dequantize_to_bf16, load_quantized_model, quantize_model
from .magnitude import MagnitudePruningConfig, MagnitudePruningStage
from .code_rounding import round_checkpoint
from .embedding import TENSOR_NAME
from .logit_sharpen import sharpen_checkpoint
from .vocab_embedding import (
    CZIP_FILENAME,
    pack_low_bit_checkpoint,
    pack_vocab_checkpoint,
    unpack_vocab_checkpoint,
)
from .utils import PhaseTimer, ProjectSettings, configure_logging, get_logger, load_settings
from ..io.checkpoint import (
    RunStorage,
    build_metadata,
    load_compressed_checkpoint,
    save_compressed_checkpoint,
)
from ..io.hf import HuggingFaceModelIO, release_model


LOGGER = get_logger("compression.recipe")


class CompressionRecipe:
    """Run the configured compression recipe through the evaluator API."""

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
        checkpoint_path: str | Path,
        output_path: str | Path,
        sparsity: float | None = None,
    ) -> None:
        """Load a base checkpoint, apply the configured compression recipe, and save the compressed checkpoint."""

        total_timer = PhaseTimer(LOGGER, "compression recipe")
        total_timer.__enter__()

        active_settings = self._settings_for_sparsity(sparsity)

        base_model_name = model_name or active_settings.model.base_model

        model: PreTrainedModel | None = None

        pruning_timer = None
        model_timer = None
        recovery_timer = None

        try:
            original_model_path = snapshot_download(
                repo_id=base_model_name,
                local_files_only=True,
            )
        except Exception as e:
            LOGGER.error(f"Failed to download original model: {e}")
            raise

        try:
            # ============================================================
            # MAGNITUDE PRUNING PIPELINE
            # ============================================================
            if active_settings.pruning.method == "magnitude":

                # --------------------------------------------------------
                # Load model
                # --------------------------------------------------------
                with PhaseTimer(LOGGER, "model loading") as model_timer:
                    model = self.model_io.load_model(str(checkpoint_path))

                assert model is not None, "Model loading failed"

                context = CompressionContext(
                    model=model,
                    settings=active_settings,
                )

                # --------------------------------------------------------
                # Magnitude pruning
                # --------------------------------------------------------
                with PhaseTimer(
                    LOGGER,
                    "magnitude pruning",
                ) as pruning_timer:
                    pruning_stage = MagnitudePruningStage(
                        MagnitudePruningConfig(
                            sparsity=active_settings.magnitude.sparsity,
                            min_tensor_ndim=active_settings.magnitude.min_tensor_ndim,
                        )
                    )
                    pruning_stage.apply(context)

                # --------------------------------------------------------
                # Transfer learning
                # --------------------------------------------------------
                if active_settings.finetune.enabled:
                    with PhaseTimer(
                        LOGGER,
                        "magnitude transfer learning",
                    ):
                        TransferLearningStage().apply(context)
                else:
                    LOGGER.info("Skipping transfer learning")

                # --------------------------------------------------------
                # Quantization-aware finetuning
                # --------------------------------------------------------
                if active_settings.qat.enabled:
                    with PhaseTimer(
                        LOGGER,
                        "quantization-aware finetuning",
                    ) as recovery_timer:
                        QATStage().apply(context)

            else:
                raise ValueError(
                    f"Unsupported pruning method: "
                    f"{active_settings.pruning.method}"
                )

            # ============================================================
            # COMMON METADATA
            # ============================================================
            storage = RunStorage(active_settings)
            run_id = storage.begin_run()

            metadata = build_metadata(
                model_name=base_model_name,
                statistics=context.artifacts[
                    CompressionArtifact.PRUNING_STATISTICS
                ],
                settings=active_settings,
                run_id=run_id,
                runtime_seconds={
                    "model_loading": (
                        model_timer.elapsed_seconds
                        if model_timer is not None
                        else 0.0
                    ),
                    "pruning": (
                        pruning_timer.elapsed_seconds
                        if pruning_timer is not None
                        else 0.0
                    ),
                    "recovery": (
                        recovery_timer.elapsed_seconds
                        if recovery_timer is not None
                        else 0.0
                    ),
                },
            )

            # ============================================================
            # COMMON GPTQ / CHECKPOINT SERIALIZATION
            # ============================================================
            with PhaseTimer(
                LOGGER,
                "checkpoint serialization",
            ) as serialization_timer:

                # --------------------------------------------------------
                # QAT codes, stored directly without GPTQ
                # --------------------------------------------------------
                if active_settings.qat.enabled:
                    pack_low_bit_checkpoint(
                        output_path,
                        model.state_dict(),
                        context.artifacts[
                            CompressionArtifact.LOW_BIT_WEIGHTS
                        ],
                        active_settings.project_root
                        / active_settings.vocab_embedding.keep_file,
                        bits=active_settings.qat.bits,
                        group_size=active_settings.qat.group_size,
                        embedding_bits=active_settings.vocab_embedding.bits,
                        embedding_group_size=(
                            active_settings.vocab_embedding.group_size
                        ),
                        rotations=context.artifacts.get(
                            CompressionArtifact.ROTATIONS
                        ),
                        code_layout=active_settings.qat.code_layout,
                    )

                    AutoTokenizer.from_pretrained(
                        base_model_name,
                        trust_remote_code=(
                            active_settings.model.trust_remote_code
                        ),
                    ).save_pretrained(output_path)

                    _copy_original_model_config(
                        original_model_path,
                        output_path,
                    )

                    _copy_processor_assets(
                        original_model_path,
                        output_path,
                    )

                    checkpoint_size = _directory_size(
                        output_path
                    )

                # --------------------------------------------------------
                # Dense GPTQ
                #
                # This is also used by the magnitude pipeline.
                # --------------------------------------------------------
                elif active_settings.gptq.enabled:

                    tokenizer = AutoTokenizer.from_pretrained(
                        base_model_name,
                        trust_remote_code=(
                            active_settings.model.trust_remote_code
                        ),
                    )

                    with tempfile.TemporaryDirectory() as temp_dir:

                        model.save_pretrained(temp_dir)
                        tokenizer.save_pretrained(temp_dir)

                        del model
                        model = None
                        release_model()

                        quantize_model(
                            model_path=temp_dir,
                            output_directory=output_path,
                            settings=active_settings,
                        )

                    LOGGER.info(
                        "Copying original model config to output path"
                    )

                    _copy_original_model_config(
                        original_model_path,
                        output_path,
                    )

                    LOGGER.info(
                        "Copying processor assets to output path"
                    )

                    _copy_processor_assets(
                        original_model_path,
                        output_path,
                    )

                    if active_settings.logit_sharpen.factor != 1.0:
                        sharpen_checkpoint(
                            output_path,
                            active_settings.logit_sharpen.factor,
                        )

                    if active_settings.code_rounding.enabled:
                        round_checkpoint(
                            output_path,
                            active_settings.code_rounding.suffix,
                        )

                    if active_settings.vocab_embedding.enabled:
                        pack_vocab_checkpoint(
                            output_path,
                            active_settings.project_root
                            / active_settings.vocab_embedding.keep_file,
                            bits=active_settings.vocab_embedding.bits,
                            group_size=(
                                active_settings.vocab_embedding.group_size
                            ),
                        )

                    checkpoint_size = _directory_size(
                        output_path
                    )

                # --------------------------------------------------------
                # No GPTQ
                # --------------------------------------------------------
                else:

                    payload = {
                        "model_name": base_model_name,
                        "state_dict": model.state_dict(),
                        "metadata": metadata,
                    }

                    checkpoint_size = save_compressed_checkpoint(
                        payload,
                        output_path,
                    )

            # ============================================================
            # SAVE EXPERIMENT METADATA
            # ============================================================
            metadata["checkpoint_size_bytes"] = checkpoint_size

            metadata["runtime_seconds"][
                "checkpoint_serialization"
            ] = serialization_timer.elapsed_seconds

            with PhaseTimer(
                LOGGER,
                "saving experiment metadata",
            ):
                storage.persist_compressed(
                    output_path,
                    metadata,
                )

            total_timer.__exit__(None, None, None)

            metadata["runtime_seconds"][
                "total"
            ] = total_timer.elapsed_seconds

            storage.update_metadata(metadata)

            LOGGER.info(
                "Compression pipeline complete: requested=%.4f achieved=%.4f",
                active_settings.magnitude.sparsity,
                context.artifacts[
                    CompressionArtifact.PRUNING_STATISTICS
                ].achieved_sparsity,
            )

        finally:
            if model is not None:
                del model

            release_model()

    def restore(
        self,
        model_name: str,
        checkpoint_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Restore compressed checkpoint into a dense BF16 HF directory."""

        # A CZIP checkpoint expands to the dense GPTQ layout restored below.
        if (Path(checkpoint_path) / CZIP_FILENAME).is_file():
            with tempfile.TemporaryDirectory() as temp_dir:
                if unpack_vocab_checkpoint(checkpoint_path, temp_dir):
                    self._restore_plain_weights(temp_dir, output_path)
                else:
                    self.restore(model_name, temp_dir, output_path)
            return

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

    def _restore_plain_weights(
        self,
        checkpoint_path: str | Path,
        output_path: str | Path,
    ) -> None:
        """Restore a directory whose safetensors already holds dense weights."""

        checkpoint_path = Path(checkpoint_path)

        state_dict = load_file(checkpoint_path / "model.safetensors")

        # Tied to the embedding, so the checkpoint does not store it.
        state_dict["lm_head.weight"] = state_dict[TENSOR_NAME]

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

        LOGGER.info(
            "Low-bit restoration complete: %s",
            output_path,
        )

    def _settings_for_sparsity(self, sparsity: float | None) -> ProjectSettings:
        """Use the API override while retaining the YAML default when omitted."""
        if sparsity is None:
            return self.settings
        return replace(
            self.settings,
            magnitude=replace(self.settings.magnitude, sparsity=float(sparsity)),
        )

def _directory_size(directory: str | Path) -> int:
    path = Path(directory)
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())

def _copy_tokenizer(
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
