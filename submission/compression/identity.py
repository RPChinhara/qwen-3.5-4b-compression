"""Lossless tensor handling for state that a pruner must leave unchanged."""

from __future__ import annotations

import torch


class IdentityTransform:
    """Detach, move, and clone a tensor without changing its values."""

    def apply(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return an independent, contiguous CPU copy of ``tensor``."""
        return tensor.detach().to(device="cpu").contiguous().clone()
