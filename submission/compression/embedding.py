"""Per-row symmetric INT8 quantization of the token embedding.

The module is independent of Hugging Face/checkpoint code, so the quantization
can be validated on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


BITS = 8
QMAX = 127
SCHEME = "per_row_symmetric_int8"
TENSOR_NAME = "model.embed_tokens.weight"


@dataclass(frozen=True)
class QuantizedEmbedding:
    """Compact representation of a per-row symmetric INT8 embedding."""

    qweight: torch.Tensor
    scales: torch.Tensor
    original_shape: tuple[int, int]
    original_dtype: torch.dtype
    bits: int = BITS
    scheme: str = SCHEME

    def __post_init__(self) -> None:
        if self.qweight.dtype != torch.int8:
            raise TypeError(
                f"qweight must be torch.int8, got {self.qweight.dtype}"
            )
        if self.scales.dtype != torch.float16:
            raise TypeError(
                f"scales must be torch.float16, got {self.scales.dtype}"
            )
        if self.qweight.ndim != 2:
            raise ValueError("qweight must be a 2-D matrix")
        if self.scales.ndim != 1:
            raise ValueError("scales must be a 1-D vector")
        if self.qweight.shape[0] != self.scales.shape[0]:
            raise ValueError(
                "qweight rows and scales length must match: "
                f"{self.qweight.shape[0]} != {self.scales.shape[0]}"
            )
        if tuple(self.qweight.shape) != tuple(self.original_shape):
            raise ValueError(
                "qweight shape does not match original_shape: "
                f"{tuple(self.qweight.shape)} != {self.original_shape}"
            )

    @property
    def stored_bytes(self) -> int:
        return (
            self.qweight.numel() * self.qweight.element_size()
            + self.scales.numel() * self.scales.element_size()
        )


def quantize_embedding(
    weight: torch.Tensor,
    *,
    keep_on_cpu: bool = True,
) -> QuantizedEmbedding:
    """Quantize an embedding matrix to per-row symmetric INT8."""
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.ndim != 2:
        raise ValueError(
            f"embedding weight must be 2-D, got shape={tuple(weight.shape)}"
        )
    if not weight.is_floating_point():
        raise TypeError(
            f"embedding weight must be floating point, got {weight.dtype}"
        )

    original_shape = tuple(weight.shape)
    original_dtype = weight.dtype
    work = weight.detach().to(device="cpu", dtype=torch.float32)

    max_abs = work.abs().amax(dim=1)
    scales = max_abs / QMAX
    safe_scales = torch.where(
        scales > 0,
        scales,
        torch.ones_like(scales),
    )

    qweight = torch.round(work / safe_scales.unsqueeze(1))
    qweight = qweight.clamp(-QMAX, QMAX).to(torch.int8)
    scales = scales.to(torch.float16)

    if not keep_on_cpu:
        device = weight.device
        qweight = qweight.to(device)
        scales = scales.to(device)

    return QuantizedEmbedding(
        qweight=qweight,
        scales=scales,
        original_shape=original_shape,  # type: ignore[arg-type]
        original_dtype=original_dtype,
    )


def dequantize_embedding(
    quantized: QuantizedEmbedding,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Reconstruct a per-row INT8 embedding."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported reconstruction dtype: {dtype}")

    qweight = quantized.qweight
    scales = quantized.scales

    if device is not None:
        qweight = qweight.to(device)
        scales = scales.to(device)

    return (
        qweight.to(torch.float32)
        * scales.to(torch.float32).unsqueeze(1)
    ).to(dtype)


def quantized_embedding_from_state_dict(
    state_dict: dict[str, torch.Tensor],
    name: str = TENSOR_NAME,
) -> QuantizedEmbedding:
    """Convenience wrapper for an HF state_dict."""
    if name not in state_dict:
        raise KeyError(f"Embedding tensor not found: {name}")
    return quantize_embedding(state_dict[name])


def quantization_metrics(
    original: torch.Tensor,
    reconstructed: torch.Tensor,
) -> dict[str, float]:
    """Return reconstruction metrics."""
    original_cpu = original.detach().cpu()
    reconstructed_cpu = reconstructed.detach().cpu()

    a = original_cpu.to(torch.float32)
    b = reconstructed_cpu.to(torch.float32)
    error = (a - b).abs()
    denom = a.abs().clamp_min(1e-12)

    # FP64 reduction avoids large-reduction error on the 635M-element
    # Qwen embedding.
    af = a.flatten().to(torch.float64)
    bf = b.flatten().to(torch.float64)

    dot = torch.sum(af * bf)
    norm_a = torch.linalg.vector_norm(af)
    norm_b = torch.linalg.vector_norm(bf)
    cosine = (
        dot / (norm_a * norm_b).clamp_min(1e-300)
    ).item()

    return {
        "max_abs_error": float(error.max().item()),
        "mean_abs_error": float(error.mean().item()),
        "rmse": float(torch.sqrt(torch.mean(error.square())).item()),
        "mean_relative_abs_error": float(
            (error / denom).mean().item()
        ),
        "cosine_similarity": float(cosine),
        "original_bytes": float(
            original_cpu.numel() * original_cpu.element_size()
        ),
    }


def storage_summary(quantized: QuantizedEmbedding) -> dict[str, Any]:
    """Return physical-storage information."""
    dense_bf16_bytes = quantized.qweight.numel() * 2
    quantized_bytes = quantized.stored_bytes

    return {
        "shape": quantized.original_shape,
        "bits": quantized.bits,
        "scheme": quantized.scheme,
        "qweight_dtype": str(quantized.qweight.dtype),
        "scale_dtype": str(quantized.scales.dtype),
        "dense_bf16_bytes": dense_bf16_bytes,
        "quantized_bytes": quantized_bytes,
        "ratio": quantized_bytes / dense_bf16_bytes,
        "reduction": 1.0 - quantized_bytes / dense_bf16_bytes,
    }
