"""Core types shared by concrete compression methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping

import torch


@dataclass(frozen=True)
class PruningStatistics:
    """Measurements emitted by a compression pass."""

    total_parameters: int
    prunable_parameters: int
    zero_parameters: int
    newly_pruned_parameters: int

    @property
    def achieved_sparsity(self) -> float:
        """Return the fraction of prunable values that are zero after pruning."""
        if self.prunable_parameters == 0:
            return 0.0
        return self.zero_parameters / self.prunable_parameters


@dataclass(frozen=True)
class CompressionResult:
    """The CPU checkpoint state and measurements from a compression method."""

    state_dict: dict[str, torch.Tensor]
    statistics: PruningStatistics


class CompressionMethod(ABC):
    """A state-dict transformation used by the compression recipe."""

    @abstractmethod
    def compress(self, state_dict: Mapping[str, torch.Tensor]) -> CompressionResult:
        """Transform ``state_dict`` into a serializable compressed state."""
