"""Post-pruning calibration."""

from __future__ import annotations

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from tqdm.auto import tqdm

from ..compression.utils import CalibrationSettings, get_logger
from .dataset import CalibrationDataset

LOGGER = get_logger("calibration.post_pruning")


def post_pruning_calibration(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: CalibrationDataset,
    settings: CalibrationSettings,
) -> None:
    """
    Run a forward-only calibration pass on the pruned model.

    This function intentionally performs no optimization. It provides a
    reusable calibration stage that later recovery methods (bias correction,
    sparse fine-tuning, activation rescaling, etc.) can build upon.
    """

    LOGGER.info(
        "Starting post-pruning calibration on %d samples",
        len(dataset.samples),
    )

    model.eval()

    device = next(model.parameters()).device

    with torch.inference_mode():
        for text in tqdm(
            dataset.samples,
            desc="Post-pruning calibration",
            unit="sample",
        ):
            encoded = tokenizer(
                text,
                truncation=True,
                max_length=settings.max_length,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            model(**encoded)

    LOGGER.info("Finished post-pruning calibration")