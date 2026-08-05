"""Forward-hook activation measurement for every linear layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch

from ..compression.utils import get_logger


LOGGER = get_logger("calibration.hooks")


@dataclass(frozen=True)
class ModuleActivationStatistics:
    """Streaming activation statistics for one named ``nn.Linear`` module."""

    module_name: str
    sample_count: int
    call_count: int
    element_count: int
    mean_absolute_activation: float
    l2_norm: float


@dataclass(frozen=True)
class CalibrationStatistics:
    """Serializable activation statistics indexed by module name."""

    sample_count: int
    module_statistics: dict[str, ModuleActivationStatistics]

    def to_dict(self) -> dict[str, Any]:
        """Convert this immutable record into JSON-compatible data."""
        return {
            "sample_count": self.sample_count,
            "module_statistics": {
                name: asdict(statistics)
                for name, statistics in self.module_statistics.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CalibrationStatistics":
        """Reconstruct statistics loaded from a calibration cache file."""
        modules = payload.get("module_statistics")
        if not isinstance(modules, dict):
            raise ValueError("Calibration cache is missing module_statistics")
        return cls(
            sample_count=int(payload["sample_count"]),
            module_statistics={
                name: ModuleActivationStatistics(**values)
                for name, values in modules.items()
                if isinstance(name, str) and isinstance(values, dict)
            },
        )


class ActivationRecorder:
    """Collect input-activation summaries without retaining activation tensors."""

    def __init__(self) -> None:
        self._absolute_sums: dict[str, float] = {}
        self._squared_sums: dict[str, float] = {}
        self._elements: dict[str, int] = {}
        self._samples: dict[str, int] = {}
        self._calls: dict[str, int] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def attach_linear_layers(self, model: torch.nn.Module) -> int:
        """Register forward hooks on every named :class:`torch.nn.Linear` layer."""
        if self._handles:
            raise RuntimeError("ActivationRecorder is already attached")
        registered = 0
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                self._handles.append(module.register_forward_hook(self._hook(name)))
                registered += 1
                LOGGER.debug("Registered activation hook: %s", name)
        if registered == 0:
            LOGGER.warning("No nn.Linear layers found for activation calibration")
        else:
            LOGGER.info("Registered activation hooks on %d linear layers", registered)
        return registered

    def statistics(self, sample_count: int) -> CalibrationStatistics:
        """Produce immutable module statistics from accumulated scalar totals."""
        summaries = {
            name: ModuleActivationStatistics(
                module_name=name,
                sample_count=self._samples[name],
                call_count=self._calls[name],
                element_count=self._elements[name],
                mean_absolute_activation=self._absolute_sums[name] / self._elements[name],
                l2_norm=math.sqrt(self._squared_sums[name]),
            )
            for name in self._calls
            if self._elements[name]
        }
        for name, summary in summaries.items():
            LOGGER.debug(
                "Activation %s: samples=%d mean_abs=%.6f l2=%.6f",
                name,
                summary.sample_count,
                summary.mean_absolute_activation,
                summary.l2_norm,
            )
        return CalibrationStatistics(sample_count=sample_count, module_statistics=summaries)

    def close(self) -> None:
        """Remove every registered hook."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "ActivationRecorder":
        """Support ``with ActivationRecorder()`` usage."""
        return self

    def __exit__(self, *_: object) -> None:
        """Remove hooks on context-manager exit."""
        self.close()

    def _hook(self, name: str):
        def observe(
            _module: torch.nn.Module,
            inputs: tuple[object, ...],
            _output: object,
        ) -> None:
            tensor = _first_tensor(inputs)
            if tensor is None or tensor.numel() == 0:
                LOGGER.warning("Skipped empty activation for layer %s", name)
                return
            values = tensor.detach().to(dtype=torch.float32)
            batch_samples = values.shape[0] if values.ndim else 1
            self._calls[name] = self._calls.get(name, 0) + 1
            self._samples[name] = self._samples.get(name, 0) + batch_samples
            self._elements[name] = self._elements.get(name, 0) + values.numel()
            self._absolute_sums[name] = self._absolute_sums.get(name, 0.0) + values.abs().sum().item()
            self._squared_sums[name] = self._squared_sums.get(name, 0.0) + values.square().sum().item()

        return observe


def _first_tensor(values: tuple[object, ...]) -> torch.Tensor | None:
    """Return the first tensor in a module's input tuple."""
    return next((value for value in values if isinstance(value, torch.Tensor)), None)
