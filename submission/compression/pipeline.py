from __future__ import annotations

from collections.abc import Sequence

from .base import CompressionContext, CompressionStage
from .utils import get_logger

LOGGER = get_logger("compression.pipeline")


class CompressionPipeline:

    def __init__(
        self,
        stages: Sequence[CompressionStage],
    ) -> None:
        self.stages = list(stages)

    def run(
        self,
        context: CompressionContext,
    ) -> None:
        for stage in self.stages:
            LOGGER.info(
                "Running stage: %s",
                stage.__class__.__name__,
            )
            stage.apply(context)