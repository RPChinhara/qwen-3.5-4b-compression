"""Unstructured per-tensor magnitude pruning."""

from __future__ import annotations

from dataclasses import dataclass
import sys

import torch
from tqdm.auto import tqdm

from .base import (
    CompressionArtifact,
    CompressionContext,
    CompressionStage,
    PruningStatistics,
)
from .utils import get_logger

LOGGER = get_logger("compression.magnitude")


@dataclass(frozen=True)
class MagnitudePruningConfig:
    """Settings for the current magnitude-pruning recipe step."""

    sparsity: float
    min_tensor_ndim: int

    def validate(self) -> None:
        if not 0.0 <= self.sparsity <= 1.0:
            raise ValueError(
                f"sparsity must be in [0, 1], got {self.sparsity}"
            )
        if self.min_tensor_ndim < 0:
            raise ValueError(
                "min_tensor_ndim must be non-negative"
            )


class MagnitudePruningStage(CompressionStage):
    """Zero the smallest-magnitude values independently in each weight tensor."""

    def __init__(
        self,
        config: MagnitudePruningConfig,
    ) -> None:
        config.validate()
        self.config = config

    def run(
        self,
        context: CompressionContext,
    ) -> None:
        model = context.model

        total_parameters = 0
        prunable_parameters = 0
        zero_parameters = 0
        newly_pruned_parameters = 0

        masks: dict[str, torch.Tensor] = {}

        parameters = list(model.named_parameters())

        LOGGER.info(
            "Magnitude pruning %.1f%% sparsity on %d parameters",
            self.config.sparsity * 100,
            len(parameters),
        )

        with torch.no_grad():
            for name, parameter in tqdm(
                parameters,
                total=len(parameters),
                desc="Magnitude pruning",
                unit="tensor",
                disable=not sys.stderr.isatty(),
            ):
                tensor = parameter.data

                total_parameters += tensor.numel()

                if not self._is_prunable(tensor):
                    continue

                (
                    pruned,
                    keep_mask,
                    zeros,
                    newly_pruned,
                ) = self._prune_tensor(tensor)

                parameter.data.copy_(pruned)

                masks[name] = keep_mask

                prunable_parameters += tensor.numel()
                zero_parameters += zeros
                newly_pruned_parameters += newly_pruned

                LOGGER.debug(
                    "Pruned %s: zero_ratio=%.4f",
                    name,
                    zeros / tensor.numel(),
                )

        context.artifacts[CompressionArtifact.MASKS] = masks

        statistics = PruningStatistics(
            total_parameters=total_parameters,
            prunable_parameters=prunable_parameters,
            zero_parameters=zero_parameters,
            newly_pruned_parameters=newly_pruned_parameters,
        )

        context.artifacts[CompressionArtifact.PRUNING_STATISTICS] = statistics

    def _is_prunable(
        self,
        tensor: torch.Tensor,
    ) -> bool:
        return (
            tensor.is_floating_point()
            and tensor.ndim >= self.config.min_tensor_ndim
        )

    def _prune_tensor(
        self,
        tensor: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        int,
        int,
    ]:
        source = tensor.detach().clone(memory_format=torch.preserve_format)

        values_to_prune = int(
            source.numel() * self.config.sparsity
        )

        if values_to_prune == 0:
            keep_mask = torch.ones_like(
                source,
                dtype=torch.bool,
            )
            zeros = int(
                torch.count_nonzero(source == 0).item()
            )
            return (
                source,
                keep_mask,
                zeros,
                0,
            )

        if values_to_prune == source.numel():
            newly_pruned = int(
                torch.count_nonzero(source).item()
            )
            keep_mask = torch.zeros_like(
                source,
                dtype=torch.bool,
            )
            return (
                torch.zeros_like(source),
                keep_mask,
                source.numel(),
                newly_pruned,
            )

        magnitudes = (
            source.float()
            .abs()
            .reshape(-1)
        )

        threshold = torch.kthvalue(
            magnitudes,
            values_to_prune,
        ).values

        zero_mask = (
            source.abs()
            <= threshold.to(source.dtype)
        )

        pruned = source.masked_fill(
            zero_mask,
            0,
        )

        zeros = int(
            torch.count_nonzero(pruned == 0).item()
        )

        keep_mask = ~zero_mask

        newly_pruned = int(
            torch.count_nonzero(
                (source != 0) & zero_mask
            ).item()
        )

        return (
            pruned,
            keep_mask,
            zeros,
            newly_pruned,
        )