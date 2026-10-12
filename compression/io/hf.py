"""Hugging Face model loading and restoration helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch
from transformers import Qwen3_5Config, AutoModelForCausalLM, PreTrainedModel
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
)

from ..compression.utils import ModelSettings, get_logger


LOGGER = get_logger("io.hf")


class HuggingFaceModelIO:
    """Load source models and write restored Hugging Face checkpoints."""

    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings

    def load_model(self, model_name: str) -> PreTrainedModel:
        """Load a causal language model with the configured runtime settings."""
        dtype = getattr(torch, self.settings.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"Unsupported torch dtype: {self.settings.dtype}")
        LOGGER.info("Loading source model: %s", model_name)
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=self.settings.device_map,
            trust_remote_code=self.settings.trust_remote_code,
        )

    def restore_model(
        self,
        model_name: str,
        state_dict: Mapping[str, torch.Tensor],
    ) -> PreTrainedModel:
        """Load the source architecture and populate it with checkpoint tensors."""
        model = self.load_model(model_name)
        missing, unexpected = model.load_state_dict(dict(state_dict), strict=True)
        if missing or unexpected:
            raise RuntimeError(
                "Strict checkpoint loading returned incompatible keys: "
                f"missing={missing}, unexpected={unexpected}"
            )
        return model

    def restore_multimodal_model(
        self,
        config_source: str | Path,
        state_dict: Mapping[str, torch.Tensor],
    ) -> PreTrainedModel:

        dtype = getattr(torch, self.settings.dtype, None)

        if not isinstance(dtype, torch.dtype):
            raise ValueError(
                f"Unsupported torch dtype: {self.settings.dtype}"
            )

        checkpoint_dir = Path(config_source)
        config_path = checkpoint_dir / "original_config.json"

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Original model config not found: {config_path}"
            )

        LOGGER.info(
            "Restoring multimodal architecture from local config: %s",
            config_path,
        )

        with config_path.open("r", encoding="utf-8") as f:
            config_dict = json.load(f)

        config = Qwen3_5Config.from_dict(config_dict)

        # Instantiate architecture only.
        model = Qwen3_5ForConditionalGeneration(config)
        model = model.to(dtype=dtype)

        multimodal_state_dict = {}

        for name, tensor in state_dict.items():

            if name.startswith("model.embed_tokens."):
                new_name = (
                    "model.language_model."
                    + name[len("model."):]
                )

            elif name.startswith("model.layers."):
                new_name = (
                    "model.language_model."
                    + name[len("model."):]
                )

            elif name.startswith("model.norm."):
                new_name = (
                    "model.language_model."
                    + name[len("model."):]
                )

            else:
                new_name = name

            multimodal_state_dict[new_name] = tensor

        missing, unexpected = model.load_state_dict(
            multimodal_state_dict,
            strict=False,
        )

        invalid_missing = [
            key
            for key in missing
            if not key.startswith("model.visual.")
        ]

        if unexpected or invalid_missing:
            raise RuntimeError(
                "Failed to restore compressed model.\n"
                f"Unexpected keys: {unexpected}\n"
                f"Invalid missing keys: {invalid_missing}"
            )

        model.tie_weights()

        LOGGER.info(
            "Restored multimodal architecture without loading "
            "base-model weights. Missing vision tensors: %d",
            len(missing),
        )

        return model

    def save_model(self, model: PreTrainedModel, output_path: str | Path) -> None:
        """Save a model in standard Hugging Face format."""
        destination = Path(output_path)
        destination.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Writing restored Hugging Face checkpoint: %s", destination)
        model.save_pretrained(destination)


def release_model() -> None:
    """Release cached CUDA allocations after the caller drops model references."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
