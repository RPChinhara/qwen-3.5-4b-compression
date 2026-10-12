from __future__ import annotations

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
    """Recover accuracy after pruning using QAD."""

    def apply(
        self,
        context: CompressionContext,
    ) -> None:
        settings = context.settings

        if not settings.finetune.enabled:
            LOGGER.info("Skipping sparse recovery")
            return

        LOGGER.info("Starting sparse QAD recovery")

        tokenizer = AutoTokenizer.from_pretrained(
            settings.model.base_model,
            trust_remote_code=settings.model.trust_remote_code,
        )

        dataset = load_calibration_dataset(
            settings.calibration,
        )

        sparse_finetune(
            model=context.model,
            tokenizer=tokenizer,
            dataset=dataset,
            masks=context.artifacts[
                CompressionArtifact.MASKS
            ],
            settings=settings,
        )

        LOGGER.info("Sparse QAD recovery complete")