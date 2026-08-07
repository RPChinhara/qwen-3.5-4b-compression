from __future__ import annotations

import torch
from transformers import AutoTokenizer

from ..calibration.dataset import load_calibration_dataset
from ..compression.base import (
    CompressionArtifact,
    CompressionContext,
    CompressionStage,
)
from ..compression.utils import get_logger
from .sparse_finetuning import sparse_finetune

LOGGER = get_logger("recovery.stage")


class SparseRecoveryStage(CompressionStage):
    """Recover accuracy after pruning while preserving sparsity."""

    def apply(
        self,
        context: CompressionContext,
    ) -> None:
        settings = context.settings

        if not settings.finetune.enabled:
            LOGGER.info("Skipping sparse fine-tuning")
            return

        LOGGER.info("Starting sparse fine-tuning")

        tokenizer = AutoTokenizer.from_pretrained(
            settings.model.base_model,
            trust_remote_code=settings.model.trust_remote_code,
        )

        dataset = load_calibration_dataset(
            settings.calibration,
        )

        model = context.model

        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        sparse_finetune(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            masks=context.artifacts[
                CompressionArtifact.MASKS
            ],
            settings=settings,
        )

        changed = 0

        for name, parameter in model.named_parameters():
            if not torch.equal(parameter, before[name]):
                changed += 1

        LOGGER.info(
            "%d tensors changed during fine-tuning",
            changed,
        )

        masks = context.artifacts[
            CompressionArtifact.MASKS
        ]

        for name, parameter in model.named_parameters():
            mask = masks.get(name)

            if mask is None:
                continue

            mask = mask.to(parameter.device)

            assert torch.allclose(
                parameter[mask == 0],
                torch.zeros_like(parameter[mask == 0]),
            )

        LOGGER.info("Sparse fine-tuning complete")