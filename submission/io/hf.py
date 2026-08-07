"""Hugging Face model loading and restoration helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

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
