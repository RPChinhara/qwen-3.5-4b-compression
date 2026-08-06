"""Collect feature-wise activation statistics for every Linear layer.

Running sums are accumulated without storing individual activations,
making the statistics reusable for activation-aware pruning methods.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..compression.utils import get_logger


LOGGER = get_logger("calibration.hooks")


@dataclass
class ModuleActivationStatistics:
    """Feature-wise activation statistics for one nn.Linear layer."""

    module_name: str

    sample_count: int
    call_count: int

    token_count: int

    feature_abs_sum: torch.Tensor
    feature_sq_sum: torch.Tensor

    feature_mean_abs: torch.Tensor
    feature_rms: torch.Tensor


@dataclass
class CalibrationStatistics:
    """Feature-wise activation statistics for every calibrated Linear layer."""

    sample_count: int
    module_statistics: dict[str, ModuleActivationStatistics]


class ActivationRecorder:
    """Collect input-activation summaries without retaining activation tensors."""

    def __init__(self) -> None:
        self._feature_abs_sum: dict[str, torch.Tensor] = {}

        self._feature_sq_sum: dict[str, torch.Tensor] = {}

        self._token_count: dict[str, int] = {}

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
        summaries: dict[str, ModuleActivationStatistics] = {}

        for name in self._feature_abs_sum:

            tokens = self._token_count[name]

            if tokens == 0:
                LOGGER.warning("Layer %s observed zero tokens.", name)
                continue

            feature_mean_abs = (
                self._feature_abs_sum[name]
                / tokens
            )

            feature_rms = torch.sqrt(
                self._feature_sq_sum[name]
                / tokens
            )

            summaries[name] = ModuleActivationStatistics(
                module_name=name,

                sample_count=self._samples[name],

                call_count=self._calls[name],

                token_count=tokens,

                feature_abs_sum=self._feature_abs_sum[name].clone(),

                feature_sq_sum=self._feature_sq_sum[name].clone(),

                feature_mean_abs=feature_mean_abs.clone(),

                feature_rms=feature_rms.clone(),
            )

            LOGGER.debug(
                "Layer %-60s tokens=%8d hidden_dim=%5d",
                name,
                tokens,
                feature_mean_abs.numel(),
            )

        LOGGER.info(
            "Collected activation statistics for %d Linear layers.",
            len(summaries),
        )

        return CalibrationStatistics(
            sample_count=sample_count,
            module_statistics=summaries,
        )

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
        """Create a forward hook that accumulates feature-wise activation statistics."""
        def observe(
            _module: torch.nn.Module,
            inputs: tuple[object, ...],
            _output: object,
        ) -> None:

            tensor = _first_tensor(inputs)

            if tensor is None or tensor.numel() == 0:
                LOGGER.warning("Skipped empty activation for layer %s", name)
                return

            values = tensor.detach().to(torch.float32)

            #
            # Convert activations to shape:
            #
            # (tokens, hidden_dim)
            #
            if values.ndim == 1:
                values = values.unsqueeze(0)

            elif values.ndim > 2:
                values = values.reshape(-1, values.shape[-1])

            tokens = values.shape[0]

            feature_abs = values.abs().sum(dim=0).cpu()

            feature_sq = values.square().sum(dim=0).cpu()

            batch_samples = tensor.shape[0] if tensor.ndim > 0 else 1

            if name not in self._feature_abs_sum:

                self._feature_abs_sum[name] = feature_abs.clone()

                self._feature_sq_sum[name] = feature_sq.clone()

                self._token_count[name] = tokens

                self._samples[name] = batch_samples

                self._calls[name] = 1

            else:

                self._feature_abs_sum[name] += feature_abs

                self._feature_sq_sum[name] += feature_sq

                self._token_count[name] += tokens

                self._samples[name] += batch_samples

                self._calls[name] += 1

        return observe


def _first_tensor(values: tuple[object, ...]) -> torch.Tensor | None:
    """Return the first tensor in a module's input tuple."""
    return next((value for value in values if isinstance(value, torch.Tensor)), None)
