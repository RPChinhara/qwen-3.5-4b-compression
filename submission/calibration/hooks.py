"""Forward-hook utilities for measuring activation tensors during calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class ActivationSummary:
    """Streaming summary statistics for activations observed at one module."""

    calls: int
    elements: int
    mean_absolute_value: float
    maximum_absolute_value: float


class ActivationRecorder:
    """Collect bounded activation summaries without retaining model outputs."""

    def __init__(self) -> None:
        self._totals: dict[str, float] = {}
        self._maxima: dict[str, float] = {}
        self._elements: dict[str, int] = {}
        self._calls: dict[str, int] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def attach(self, named_modules: Iterable[tuple[str, torch.nn.Module]]) -> None:
        """Attach one forward hook to each named module."""
        if self._handles:
            raise RuntimeError("ActivationRecorder is already attached")
        for name, module in named_modules:
            self._handles.append(module.register_forward_hook(self._hook(name)))

    def summaries(self) -> dict[str, ActivationSummary]:
        """Return activation summaries accumulated since :meth:`attach`."""
        return {
            name: ActivationSummary(
                calls=self._calls[name],
                elements=self._elements[name],
                mean_absolute_value=self._totals[name] / self._elements[name],
                maximum_absolute_value=self._maxima[name],
            )
            for name in self._calls
            if self._elements[name]
        }

    def close(self) -> None:
        """Remove all registered hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "ActivationRecorder":
        """Support ``with ActivationRecorder()`` usage."""
        return self

    def __exit__(self, *_: object) -> None:
        """Remove hooks when leaving a context manager."""
        self.close()

    def _hook(self, name: str):
        def observe(
            _module: torch.nn.Module,
            _inputs: tuple[object, ...],
            output: object,
        ) -> None:
            tensor = _first_tensor(output)
            if tensor is None or tensor.numel() == 0:
                return
            values = tensor.detach().float().abs()
            self._calls[name] = self._calls.get(name, 0) + 1
            self._elements[name] = self._elements.get(name, 0) + values.numel()
            self._totals[name] = self._totals.get(name, 0.0) + values.sum().item()
            self._maxima[name] = max(self._maxima.get(name, 0.0), values.max().item())

        return observe


def _first_tensor(value: object) -> torch.Tensor | None:
    """Find a tensor in the common output forms emitted by HF modules."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, tuple):
        return next((item for item in value if isinstance(item, torch.Tensor)), None)
    return None
