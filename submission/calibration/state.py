from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LayerCalibration:
    """
    Calibration statistics for one Linear layer.

    Statistics are accumulated over every token seen during calibration.
    """

    layer_name: str

    input_dim: int

    token_count: int = 0

    feature_abs_sum: torch.Tensor | None = None

    feature_sq_sum: torch.Tensor | None = None

    feature_mean_abs: torch.Tensor | None = None

    feature_rms: torch.Tensor | None = None


@dataclass
class DenseCalibrationState:
    """
    Dense-model calibration produced before pruning.
    """

    dataset: str

    split: str

    samples: int

    max_length: int

    layers: dict[str, LayerCalibration]