"""The single evolving compression recipe used by the evaluator entry points."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedModel

from submission.compression.base import CompressionArtifact, CompressionContext
from submission.compression.pipeline import CompressionPipeline
from submission.recovery import sparse_finetune

from .magnitude import MagnitudePruningConfig, MagnitudePruningStage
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
        total_timer = PhaseTimer(LOGGER, "compression recipe")
        total_timer.__enter__()
        active_settings = self._settings_for_sparsity(sparsity)
        source_model = model_name or active_settings.model.base_model
        model: PreTrainedModel | None = None
        try:
            with PhaseTimer(LOGGER, "model loading") as model_timer:
                model = self.model_io.load_model(source_model)

            assert model is not None, "Model loading failed"

            calibration = self._calibrate(model, source_model, active_settings)

            calibration_settings = active_settings.calibration
            tokenizer = AutoTokenizer.from_pretrained(
                source_model,
                trust_remote_code=active_settings.model.trust_remote_code,
            )

            dataset = load_calibration_dataset(
                calibration_settings,
            )

            with PhaseTimer(LOGGER, "magnitude pruning") as pruning_timer:
                pipeline = CompressionPipeline(
                    [
                        MagnitudePruningStage(
                            MagnitudePruningConfig(
                                sparsity=active_settings.magnitude.sparsity,
                                min_tensor_ndim=active_settings.magnitude.min_tensor_ndim,
                            )
                        ),
                    ]
                )

                context = CompressionContext(
                    model=model,
                    tokenizer=tokenizer,
                    dataset=dataset,
                    settings=active_settings,
                    calibration=calibration.statistics,
                )
                pipeline.run(context)

            with PhaseTimer(LOGGER, "sparse fine-tuning") as recovery_timer:
                # check if weights changed or not after finetuning
                before = {
                    k: v.detach().clone()
                    for k, v in model.state_dict().items()
                }

                if active_settings.finetune.enabled:
                    LOGGER.info("Starting sparse fine-tuning")

                    sparse_finetune(
                        model=model,
                        tokenizer=context.tokenizer,
                        dataset=context.dataset,
                        masks=context.artifacts[CompressionArtifact.MASKS],
                        settings=active_settings,
                    )

                    changed = 0
                    
                    for name, parameter in model.named_parameters():
                        if not torch.equal(parameter, before[name]):
                            changed += 1
    
                    LOGGER.info("%d tensors changed during fine-tuning", changed)
    
                    for name, parameter in model.named_parameters():
                        mask = context.artifacts[CompressionArtifact.MASKS].get(name)
                        if mask is None:
                            continue
    
                        mask = mask.to(parameter.device)
    
                        assert torch.allclose(
                            parameter[mask == 0],
                            torch.zeros_like(parameter[mask == 0]),
                        )
                else:
                    LOGGER.info("Skipping sparse fine-tuning")

            storage = RunStorage(active_settings)
            run_id = storage.begin_run()
            
            metadata = build_metadata(
                model_name=source_model,
                statistics=context.artifacts[CompressionArtifact.PRUNING_STATISTICS],
                settings=active_settings,
                run_id=run_id,
                calibration=calibration.statistics,
                calibration_cache_hit=calibration.cache_hit,
                runtime_seconds={
                    "model_loading": model_timer.elapsed_seconds,
                    "dataset_loading": calibration.dataset_loading_seconds,
                    "calibration": calibration.calibration_seconds,
                    "pruning": pruning_timer.elapsed_seconds,
                },
            )
            payload = {
                "model_name": source_model,
                "state_dict": model.state_dict(),
                "metadata": metadata,
            }
            with PhaseTimer(LOGGER, "checkpoint serialization") as serialization_timer:
                checkpoint_size = save_compressed_checkpoint(payload, output_path)
            metadata["checkpoint_size_bytes"] = checkpoint_size
            metadata["runtime_seconds"]["checkpoint_serialization"] = serialization_timer.elapsed_seconds
            with PhaseTimer(LOGGER, "saving experiment metadata"):
                storage.persist_compressed(output_path, metadata)
            total_timer.__exit__(None, None, None)
            metadata["runtime_seconds"]["total"] = total_timer.elapsed_seconds
            storage.update_metadata(metadata)
            LOGGER.info(
                "Magnitude pruning complete: requested=%.4f achieved=%.4f",
                active_settings.magnitude.sparsity,
                context.artifacts[CompressionArtifact.PRUNING_STATISTICS].achieved_sparsity,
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
        cached_statistics = load_cached_statistics(settings.cache_path, cache_key)
        if cached_statistics is not None:
            return CalibrationRun(cached_statistics, True, 0.0, 0.0)

        with PhaseTimer(LOGGER, "calibration dataset loading") as dataset_timer:
            dataset = load_calibration_dataset(calibration_settings)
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
                    for text in tqdm(
                        dataset.samples,
                        desc="Collecting activations",
                        unit="sample",
                        disable=not sys.stderr.isatty()
                    ):
                        encoded = tokenizer(
                            text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=calibration_settings.max_length,
                        )
                        model(**{name: value.to(input_device) for name, value in encoded.items()})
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
        )

    def _settings_for_sparsity(self, sparsity: float | None) -> ProjectSettings:
        """Use the API override while retaining the YAML default when omitted."""
        if sparsity is None:
            return self.settings
        return replace(
            self.settings,
            magnitude=replace(self.settings.magnitude, sparsity=float(sparsity)),
        )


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
