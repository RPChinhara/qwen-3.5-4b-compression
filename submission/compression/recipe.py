"""The single evolving compression recipe used by the evaluator entry points."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
import tempfile
import shutil
from typing import Any, cast

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedModel
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


from submission.compression.base import CompressionArtifact, CompressionContext
from submission.recovery.qat import QATStage
from submission.recovery.stage import SparseRecoveryStage
from submission.recovery.transfer_learning import TransferLearningStage
from submission.recovery.vq import VectorQuantStage

from .gptq import dequantize_to_bf16, load_quantized_model, quantize_model
from .magnitude import MagnitudePruningConfig, MagnitudePruningStage
from .sparse_storage import (
    load_sparse_gptq_checkpoint,
    reconstruct_state_dict,
    save_sparse_gptq_checkpoint,
)
from .sparsegpt import SparseGPTPruningStage
from .code_rounding import round_checkpoint
from .embedding import TENSOR_NAME, quantize_embedding_int4
from .logit_sharpen import sharpen_checkpoint
from .vocab_embedding import (
    CZIP_FILENAME,
    pack_low_bit_checkpoint,
    pack_vector_checkpoint,
    pack_vocab_checkpoint,
    unpack_vocab_checkpoint,
)
from .utils import PhaseTimer, ProjectSettings, configure_logging, get_logger, load_settings
from ..calibration.dataset import (
    CalibrationCacheKey,
    load_cached_statistics,
    load_calibration_dataset,
    save_cached_statistics,
)
from ..calibration.hooks import ActivationRecorder, CalibrationStatistics
from ..io.checkpoint import (
    RunStorage,
    build_metadata,
    load_compressed_checkpoint,
    save_compressed_checkpoint,
    load_sparsegpt_checkpoint,
    save_sparsegpt_checkpoint
)
from ..io.hf import HuggingFaceModelIO, release_model


LOGGER = get_logger("compression.recipe")


@dataclass(frozen=True)
class CalibrationRun:
    """Calibration output and its cache/timing provenance for one recipe run."""

    statistics: CalibrationStatistics
    cache_hit: bool
    dataset_loading_seconds: float
    calibration_seconds: float
    dataset: Any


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

        sparsegpt_checkpoint = _sparsegpt_checkpoint_path(active_settings)

        calibration = None

        sparsegpt_checkpoint_timer = None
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
                    calibration=None,
                    calibration_dataset=None,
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
                    ) as transfer_learning_timer:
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

                # --------------------------------------------------------
                # Vector quantization
                # --------------------------------------------------------
                if active_settings.vector_quant.enabled:
                    with PhaseTimer(
                        LOGGER,
                        "vector quantization",
                    ) as recovery_timer:
                        VectorQuantStage().apply(context)

            # ============================================================
            # SPARSEGPT PRUNING PIPELINE
            # ============================================================
            elif active_settings.pruning.method == "sparsegpt":

                # --------------------------------------------------------
                # Load existing SparseGPT checkpoint
                # --------------------------------------------------------
                if (
                    active_settings.pruning.pattern == "2:4"
                    and sparsegpt_checkpoint.exists()
                ):
                    LOGGER.info(
                        "Loading existing SparseGPT checkpoint: %s",
                        sparsegpt_checkpoint,
                    )

                    with PhaseTimer(
                        LOGGER,
                        "SparseGPT checkpoint loading",
                    ) as checkpoint_timer:
                        model = self.model_io.load_model(
                            str(sparsegpt_checkpoint)
                        )

                        sparse_masks, pruning_statistics, sparsegpt_metadata = (
                            load_sparsegpt_checkpoint(
                                sparsegpt_checkpoint
                            )
                        )

                    context = CompressionContext(
                        model=model,
                        settings=active_settings,
                        calibration=None,
                        calibration_dataset=None,
                    )

                    context.artifacts[
                        CompressionArtifact.MASKS
                    ] = sparse_masks

                    context.artifacts[
                        CompressionArtifact.PRUNING_STATISTICS
                    ] = pruning_statistics

                # --------------------------------------------------------
                # Original → calibration → SparseGPT
                # --------------------------------------------------------
                else:
                    with PhaseTimer(
                        LOGGER,
                        "model loading",
                    ) as model_timer:
                        model = self.model_io.load_model(
                            str(checkpoint_path)
                        )

                    assert model is not None, "Model loading failed"

                    calibration = self._calibrate(
                        model,
                        base_model_name,
                        active_settings,
                    )

                    context = CompressionContext(
                        model=model,
                        settings=active_settings,
                        calibration=calibration.statistics,
                        calibration_dataset=calibration.dataset,
                    )

                    with PhaseTimer(
                        LOGGER,
                        "pruning",
                    ) as pruning_timer:
                        pruning_stage = self._pruning_stage(
                            active_settings
                        )
                        pruning_stage.apply(context)

                    # ----------------------------------------------------
                    # Save immutable SparseGPT 2:4 checkpoint
                    # ----------------------------------------------------
                    if (
                        active_settings.pruning.method == "sparsegpt"
                        and active_settings.pruning.pattern == "2:4"
                    ):
                        with PhaseTimer(
                            LOGGER,
                            "SparseGPT checkpoint",
                        ) as sparsegpt_checkpoint_timer:
                            self._save_sparsegpt_checkpoint(
                                context=context,
                                model_name=base_model_name,
                                settings=active_settings,
                                original_model_path=original_model_path,
                            )

                # --------------------------------------------------------
                # QAD / sparse recovery
                #
                # IMPORTANT:
                # This is ONLY inside the SparseGPT branch.
                # Magnitude pruning will never execute this.
                # --------------------------------------------------------
                with PhaseTimer(
                    LOGGER,
                    "sparse recovery",
                ) as recovery_timer:
                    SparseRecoveryStage().apply(context)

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

            calibration_statistics = (
                calibration.statistics
                if calibration is not None
                else None
            )

            calibration_cache_hit = (
                calibration.cache_hit
                if calibration is not None
                else True
            )

            metadata = build_metadata(
                model_name=base_model_name,
                statistics=context.artifacts[
                    CompressionArtifact.PRUNING_STATISTICS
                ],
                settings=active_settings,
                run_id=run_id,
                calibration=calibration_statistics,
                calibration_cache_hit=calibration_cache_hit,
                runtime_seconds={
                    "model_loading": (
                        model_timer.elapsed_seconds
                        if model_timer is not None
                        else 0.0
                    ),
                    "dataset_loading": (
                        calibration.dataset_loading_seconds
                        if calibration is not None
                        else 0.0
                    ),
                    "calibration": (
                        calibration.calibration_seconds
                        if calibration is not None
                        else 0.0
                    ),
                    "pruning": (
                        pruning_timer.elapsed_seconds
                        if pruning_timer is not None
                        else 0.0
                    ),
                    "sparsegpt_checkpoint": (
                        sparsegpt_checkpoint_timer.elapsed_seconds
                        if sparsegpt_checkpoint_timer is not None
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
                # QAT or vector codes, stored directly without GPTQ
                # --------------------------------------------------------
                if (
                    active_settings.qat.enabled
                    or active_settings.vector_quant.enabled
                ):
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
                        )
                    else:
                        pack_vector_checkpoint(
                            output_path,
                            model.state_dict(),
                            context.artifacts[
                                CompressionArtifact.VECTOR_WEIGHTS
                            ],
                            active_settings.project_root
                            / active_settings.vocab_embedding.keep_file,
                            code_bits=active_settings.vector_quant.code_bits,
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
                # SparseGPT 2:4 + GPTQ
                # --------------------------------------------------------
                elif (
                    active_settings.gptq.enabled
                    and active_settings.pruning.method == "sparsegpt"
                    and active_settings.pruning.pattern == "2:4"
                ):
                    sparse_masks = context.artifacts.get(
                        CompressionArtifact.MASKS
                    )

                    if sparse_masks is None:
                        raise RuntimeError(
                            "SparseGPT masks are required for "
                            "2:4-aware GPTQ serialization."
                        )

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

                        quantized_model = quantize_model(
                            model_path=temp_dir,
                            output_directory=None,
                            settings=active_settings,
                        )

                        tokenizer.save_pretrained(output_path)

                        try:
                            LOGGER.info(
                                "Quantizing token embedding to INT4"
                            )

                            embedding = (
                                quantized_model.model.get_input_embeddings()
                            )

                            if (
                                embedding is None
                                or not hasattr(embedding, "weight")
                            ):
                                raise RuntimeError(
                                    "Model does not expose an input embedding weight."
                                )

                            quantized_embedding = quantize_embedding_int4(
                                embedding.weight,
                                group_size=128,
                                keep_on_cpu=True,
                            )

                            LOGGER.info(
                                "INT4 embedding: shape=%s qweight=%s scales=%s",
                                quantized_embedding.original_shape,
                                tuple(
                                    quantized_embedding.qweight_packed.shape
                                ),
                                tuple(
                                    quantized_embedding.scales.shape
                                ),
                            )

                            checkpoint_size = save_sparse_gptq_checkpoint(
                                model=quantized_model.model,
                                sparse_masks=sparse_masks,
                                output_path=output_path,
                                model_name=base_model_name,
                                metadata=metadata,
                                quantized_embedding=quantized_embedding,
                            )

                            LOGGER.info(
                                "Copying original model config to output path"
                            )

                            _copy_original_model_config(
                                original_model_path,
                                output_path,
                            )

                            LOGGER.info(
                                "Copying tokenizer assets to output path"
                            )

                            tokenizer.save_pretrained(output_path)

                            checkpoint_size = _directory_size(
                                output_path
                            )

                        finally:
                            del quantized_model
                            release_model()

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

    def _calibrate(
        self,
        model: PreTrainedModel,
        model_name: str,
        settings: ProjectSettings,
    ) -> CalibrationRun:
        """Load cached linear activations or collect them with model inference."""

        if not isinstance(model, torch.nn.Module):
            raise TypeError("Calibration requires a torch.nn.Module")
        calibration_settings = settings.calibration
        cache_key = CalibrationCacheKey(
            model_name=model_name,
            dataset=calibration_settings.dataset,
            split=calibration_settings.split,
            samples=calibration_settings.samples,
            max_length=calibration_settings.max_length,
            seed=calibration_settings.seed,
        )
        with PhaseTimer(LOGGER, "calibration dataset loading") as dataset_timer:
            dataset = load_calibration_dataset(calibration_settings)

        cached_statistics = load_cached_statistics(settings.cache_path, cache_key)

        if cached_statistics is not None:
            return CalibrationRun(
                statistics=cached_statistics,
                cache_hit=True,
                dataset_loading_seconds=dataset_timer.elapsed_seconds,
                calibration_seconds=0.0,
                dataset=dataset,
            )

        with PhaseTimer(LOGGER, "activation calibration") as calibration_timer:
            LOGGER.info("Loading tokenizer for activation calibration")
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=settings.model.trust_remote_code,
            )
            input_device = _input_device(model)
            was_training = model.training
            model.eval()
            try:
                with ActivationRecorder() as recorder, torch.inference_mode():
                    recorder.attach_linear_layers(model)
                    
                    for i, text in enumerate(dataset.samples, start=1):
                        encoded = tokenizer(
                            text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=calibration_settings.max_length,
                        )

                        model(**{
                            name: value.to(input_device)
                            for name, value in encoded.items()
                        })

                        if i % 100 == 0 or i == len(dataset.samples):
                            LOGGER.info(
                                "Activation calibration: %d/%d samples",
                                i,
                                len(dataset.samples),
                            )
                    
                    statistics = recorder.statistics(len(dataset.samples))

                    layer_name, layer = next(iter(statistics.module_statistics.items()))
                    LOGGER.info(
                        "Example layer %s | mean_abs=%s | rms=%s",
                        layer_name,
                        tuple(layer.feature_mean_abs.shape),
                        tuple(layer.feature_rms.shape),
                    )
            finally:
                model.train(was_training)
        save_cached_statistics(settings.cache_path, cache_key, statistics)
        return CalibrationRun(
            statistics=statistics,
            cache_hit=False,
            dataset_loading_seconds=dataset_timer.elapsed_seconds,
            calibration_seconds=calibration_timer.elapsed_seconds,
            dataset=dataset,
        )

    def _save_sparsegpt_checkpoint(
        self,
        *,
        context: CompressionContext,
        model_name: str,
        settings: ProjectSettings,
        original_model_path: str | Path,
    ) -> Path:
        """
        Save the immutable BF16 SparseGPT state used as the starting
        point for QAD experiments.
        """
        checkpoint_dir = _sparsegpt_checkpoint_path(settings)

        sparse_masks = context.artifacts.get(
            CompressionArtifact.MASKS
        )

        if sparse_masks is None:
            raise RuntimeError(
                "SparseGPT masks are required for the post-SparseGPT checkpoint."
            )

        pruning_statistics = context.artifacts.get(
            CompressionArtifact.PRUNING_STATISTICS
        )

        if pruning_statistics is None:
            raise RuntimeError(
                "SparseGPT pruning statistics are required for the checkpoint."
            )

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=settings.model.trust_remote_code,
        )

        metadata: dict[str, object] = {
            "base_model": model_name,
            "pruning_method": settings.pruning.method,
            "pruning_pattern": settings.pruning.pattern,
            "sparsity": settings.magnitude.sparsity,
            "dtype": settings.model.dtype,
            "calibration": {
                "dataset": settings.calibration.dataset,
                "split": settings.calibration.split,
                "samples": settings.calibration.samples,
                "max_length": settings.calibration.max_length,
                "seed": settings.calibration.seed,
            },
        }

        save_sparsegpt_checkpoint(
            model=context.model,
            masks=sparse_masks,
            output_dir=checkpoint_dir,
            pruning_statistics=pruning_statistics,
            tokenizer=tokenizer,
            metadata=metadata,
        )

        _copy_processor_assets(
            original_model_path,
            checkpoint_dir,
        )

        return checkpoint_dir

    def _settings_for_sparsity(self, sparsity: float | None) -> ProjectSettings:
        """Use the API override while retaining the YAML default when omitted."""
        if sparsity is None:
            return self.settings
        if self.settings.pruning.method == "sparsegpt":
            if float(sparsity) != 0.5:
                raise ValueError(
                    "SparseGPT 2:4 pruning requires sparsity=None or sparsity=0.5"
                )
            sparsity = 0.5
        return replace(
            self.settings,
            magnitude=replace(self.settings.magnitude, sparsity=float(sparsity)),
        )

    def _pruning_stage(
        self,
        settings: ProjectSettings,
    ):
        if settings.pruning.method == "sparsegpt":
            return SparseGPTPruningStage()
        if settings.pruning.method == "magnitude":
            return MagnitudePruningStage(
                MagnitudePruningConfig(
                    sparsity=settings.magnitude.sparsity,
                    min_tensor_ndim=settings.magnitude.min_tensor_ndim,
                )
            )
        raise ValueError(f"Unsupported pruning method: {settings.pruning.method}")


def _input_device(model: object):
    """Find the device used by the model's input embedding layer."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("Expected a torch.nn.Module")
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if not callable(get_input_embeddings):
        raise ValueError("Model does not expose input embeddings for calibration")
    embeddings: object = get_input_embeddings()
    if embeddings is None or not hasattr(embeddings, "weight"):
        raise ValueError("Model does not expose input embeddings for calibration")
    return getattr(embeddings, "weight").device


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

def _sparsegpt_checkpoint_path(settings: ProjectSettings) -> Path:
    return (settings.project_root / "models" / "temp" / "sparsegpt")