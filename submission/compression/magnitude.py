"""Unstructured per-tensor magnitude pruning."""

from __future__ import annotations

from dataclasses import dataclass
import sys

import torch
from tqdm.auto import tqdm

from .base import CompressionMethod, CompressionResult, PruningStatistics, CompressionContext
from .identity import IdentityTransform
from .utils import get_logger


LOGGER = get_logger("compression.magnitude")


@dataclass(frozen=True)
class MagnitudePruningConfig:
    """Settings for the current magnitude-pruning recipe step."""

    sparsity: float
    min_tensor_ndim: int

    def validate(self) -> None:
        """Validate settings before any model tensors are changed."""
        if not 0.0 <= self.sparsity <= 1.0:
            raise ValueError(f"sparsity must be in [0, 1], got {self.sparsity}")
        if self.min_tensor_ndim < 0:
            raise ValueError("min_tensor_ndim must be non-negative")


class MagnitudePruner(CompressionMethod):
    """Zero the smallest-magnitude values independently in each weight tensor."""

    def __init__(self, config: MagnitudePruningConfig) -> None:
        config.validate()
        self.config = config
        self._identity = IdentityTransform()

    def compress(self, context: CompressionContext) -> CompressionResult:
        """Prune eligible tensors and preserve all remaining state losslessly."""
        state_dict = context.state_dict
        compressed: dict[str, torch.Tensor] = {}
        total_parameters = 0
        prunable_parameters = 0
        zero_parameters = 0
        newly_pruned_parameters = 0
        masks: dict[str, torch.Tensor] = {}

        LOGGER.info(
            "Magnitude pruning %.1f%% sparsity on %d tensors",
            self.config.sparsity * 100,
            len(state_dict),
        )

        for name, tensor in tqdm(
            state_dict.items(),
            total=len(state_dict),
            desc="Magnitude pruning",
            unit="tensor",
            disable=not sys.stderr.isatty()
        ):
            total_parameters += tensor.numel()
            if self._is_prunable(tensor):
                pruned, keep_mask, zeros, newly_pruned = self._prune_tensor(tensor)
                masks[name] = keep_mask
                compressed[name] = pruned
                prunable_parameters += tensor.numel()
                zero_parameters += zeros
                newly_pruned_parameters += newly_pruned
                LOGGER.debug(
                    "Pruned %s: zero_ratio=%.4f",
                    name,
                    zeros / tensor.numel(),
                )
            else:
                compressed[name] = self._identity.apply(tensor)

        return CompressionResult(
            state_dict=compressed,
            statistics=PruningStatistics(
                total_parameters=total_parameters,
                prunable_parameters=prunable_parameters,
                zero_parameters=zero_parameters,
                newly_pruned_parameters=newly_pruned_parameters,
            ),
            masks=masks
        )

    def _is_prunable(self, tensor: torch.Tensor) -> bool:
        """Select floating-point weight tensors, excluding vectors and scalars."""
        return tensor.is_floating_point() and tensor.ndim >= self.config.min_tensor_ndim

    def _prune_tensor(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return a CPU tensor with its smallest magnitudes set to zero."""
        source = self._identity.apply(tensor)
        values_to_prune = int(source.numel() * self.config.sparsity)
        if values_to_prune == 0:
            keep_mask = torch.ones_like(source, dtype=torch.bool)
            zeros = int(torch.count_nonzero(source == 0).item())
            return source, keep_mask, zeros, 0
        if values_to_prune == source.numel():
            newly_pruned = int(torch.count_nonzero(source).item())
            keep_mask = torch.zeros_like(source, dtype=torch.bool)
            return torch.zeros_like(source), keep_mask, source.numel(), newly_pruned

        magnitudes = source.to(dtype=torch.float32).abs().reshape(-1)
        threshold = torch.kthvalue(magnitudes, values_to_prune).values
        zero_mask = source.abs() <= threshold.to(dtype=source.dtype)
        pruned = source.masked_fill(zero_mask, 0)
        zeros = int(torch.count_nonzero(pruned == 0).item())
        keep_mask = (~zero_mask).to(dtype=torch.bool)
        newly_pruned = int(torch.count_nonzero((source != 0) & zero_mask).item())
        return pruned, keep_mask, zeros, newly_pruned
