"""Core abstractions shared by compression algorithms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, MutableMapping
from collections import OrderedDict
from enum import Enum, auto

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from submission.calibration.dataset import CalibrationDataset
from submission.compression.utils import ProjectSettings

from ..calibration.hooks import CalibrationStatistics


# ---------------------------------------------------------------------
# Compression context
# ---------------------------------------------------------------------


@dataclass
class CompressionContext:
    """
    Shared information available to every compression algorithm.

    The context grows as the project evolves without changing the public
    interface of compression methods.
    """

    model: PreTrainedModel

    tokenizer: PreTrainedTokenizerBase

    dataset: CalibrationDataset

    settings: ProjectSettings

    calibration: CalibrationStatistics | None = None

    artifacts: dict[CompressionArtifact, Any] = field(default_factory=dict)

    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------
# Compression statistics
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class PruningStatistics:
    """Measurements emitted by a compression pass."""

    total_parameters: int

    prunable_parameters: int

    zero_parameters: int

    newly_pruned_parameters: int

    @property
    def achieved_sparsity(self) -> float:
        """Fraction of prunable parameters that are zero."""

        if self.prunable_parameters == 0:
            return 0.0

        return self.zero_parameters / self.prunable_parameters

# ---------------------------------------------------------------------
# Compression interface
# ---------------------------------------------------------------------


class CompressionStage(ABC):
    """Base interface implemented by every compression algorithm."""

    @abstractmethod
    def run(
        self,
        context: CompressionContext,
    ) -> None:
        """
        Compress the model contained in ``context``.

        Parameters
        ----------
        context
            CompressionContext containing the model, state_dict,
            calibration statistics, and any future metadata required by
            the compression algorithm.

        Returns
        -------
        CompressionResult
            The compressed state_dict together with compression
            statistics.
        """
        raise NotImplementedError

class CompressionArtifact(Enum):
    """Keys used to store intermediate results in the compression context."""

    MASKS = auto()

    PRUNING_STATISTICS = auto()

    HESSIAN = auto()

    ACTIVATIONS = auto()

    GPTQ = auto()

    SERIALIZATION = auto()

    CHECKPOINT = auto()

    SERIALIZED_MODEL = auto()