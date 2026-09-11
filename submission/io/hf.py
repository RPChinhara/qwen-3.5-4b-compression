"""Hugging Face model loading and restoration helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from transformers import AutoModelForCausalLM, PreTrainedModel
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
        model_name: str,
        state_dict: Mapping[str, torch.Tensor],
    ) -> PreTrainedModel:
        """Restore compressed language weights into the full Qwen3.5 multimodal model.

        The checkpoint contains only the compressed language-model weights.
        The intact vision tower is loaded from the base Qwen3.5 checkpoint and
        is intentionally left unchanged.
        """
        dtype = getattr(torch, self.settings.dtype, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(
                f"Unsupported torch dtype: {self.settings.dtype}"
            )

        LOGGER.info(
            "Loading multimodal base model for restoration: %s",
            model_name,
        )

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=self.settings.device_map,
            trust_remote_code=self.settings.trust_remote_code,
        )

        multimodal_state_dict: dict[str, torch.Tensor] = {}

        for name, tensor in state_dict.items():
            if name.startswith("model.embed_tokens."):
                new_name = "model.language_model." + name[len("model."):]
            elif name.startswith("model.layers."):
                new_name = "model.language_model." + name[len("model."):]
            elif name.startswith("model.norm."):
                new_name = "model.language_model." + name[len("model."):]
            else:
                new_name = name

            multimodal_state_dict[new_name] = tensor

        missing, unexpected = model.load_state_dict(
            multimodal_state_dict,
            strict=False,
        )

        # The compressed checkpoint intentionally does not contain the vision
        # tower. Those weights must remain from the base model.
        unexpected_keys = list(unexpected)
        invalid_missing = [
            key
            for key in missing
            if not key.startswith("model.visual.")
        ]

        if unexpected_keys or invalid_missing:
            raise RuntimeError(
                "Multimodal checkpoint loading returned incompatible keys: "
                f"missing_non_visual={invalid_missing}, "
                f"unexpected={unexpected_keys}"
            )

        LOGGER.info(
            "Multimodal restoration loaded %d checkpoint tensors; "
            "preserved %d vision tensors from the base model.",
            len(state_dict),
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
