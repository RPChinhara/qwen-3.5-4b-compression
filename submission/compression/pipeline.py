from __future__ import annotations

from collections.abc import Sequence

from .base import CompressionContext, CompressionStage


class CompressionPipeline:

    def __init__(
        self,
        stages: Sequence[CompressionStage],
    ) -> None:
        self._stages = tuple(stages)

    def run(
        self,
        context: CompressionContext,
    ) -> None:
        for stage in self._stages:
            stage.run(context)