"""Vector quantization of the merged model, ahead of serialization."""

from __future__ import annotations

import math

import torch

from ..compression.base import CompressionArtifact, CompressionContext, CompressionStage
from ..compression.utils import get_logger
from ..compression.vector_quant import VectorWeight, dequantize_vectors, fit_vector_weight
from .qat import quantized_modules
from .transfer_learning import SEED


LOGGER = get_logger("recovery.vq")

LOG_EVERY_LAYERS = 20


class VectorQuantStage(CompressionStage):
    """Fit one codebook per quantized Linear layer."""

    def apply(self, context: CompressionContext) -> None:
        settings = context.settings.vector_quant
        modules = quantized_modules(context.model)

        weights: dict[str, VectorWeight] = {}
        signal = 0.0
        noise = 0.0

        with torch.no_grad():
            for index, (name, module) in enumerate(modules.items(), start=1):
                original = module.weight.detach().float()

                stored = fit_vector_weight(
                    original,
                    code_bits=settings.code_bits,
                    group_size=settings.group_size,
                    iterations=settings.iterations,
                    seed=SEED + index,
                )
                weights[f"{name}.weight"] = stored

                decoded = dequantize_vectors(stored).float().to(original.device)
                signal += original.pow(2).sum().item()
                noise += (original - decoded).pow(2).sum().item()

                if index % LOG_EVERY_LAYERS == 0 or index == len(modules):
                    LOGGER.info(
                        "VQ layer %d/%d | SQNR so far %.2f dB",
                        index,
                        len(modules),
                        10 * math.log10(signal / noise),
                    )

        context.artifacts[CompressionArtifact.VECTOR_WEIGHTS] = weights

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
