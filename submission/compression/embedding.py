"""Embedding-only post-training quantization.

This module deliberately has no Hugging Face/checkpoint dependencies.  It provides
a small, testable representation that can later be plugged into the existing
SparseGPT + GPTQ serializer.

Initial implementation: per-row symmetric INT8.

For W[num_embeddings, embedding_dim], each vocabulary row gets one FP16 scale:

    scale[row] = max(abs(W[row])) / 127
    q[row]     = round(W[row] / scale[row])

The stored representation is:
    qweight : int8   [num_embeddings, embedding_dim]
    scales  : float16[num_embeddings]

Dequantization returns BF16 by default.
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
    """Compact representation of one embedding matrix."""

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
    """Quantize an embedding matrix to per-row symmetric INT8.

    Args:
        weight: [vocab_size, embedding_dim] floating-point tensor.
        keep_on_cpu: Store the compact representation on CPU.

    Returns:
        QuantizedEmbedding containing only INT8 weights and FP16 scales.
    """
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

    # Compute the quantization parameters in FP32, independent of input dtype.
    work = weight.detach().to(device="cpu", dtype=torch.float32)

    max_abs = work.abs().amax(dim=1)
    scales = max_abs / QMAX

    # Avoid division by zero for a completely-zero vocabulary row.
    safe_scales = torch.where(
        scales > 0,
        scales,
        torch.ones_like(scales),
    )

    qweight = torch.round(work / safe_scales.unsqueeze(1))
    qweight = qweight.clamp(-QMAX, QMAX).to(torch.int8)

    # FP16 is sufficient for the scale metadata and keeps overhead tiny.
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
    """Reconstruct the embedding matrix."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(
            f"Unsupported reconstruction dtype: {dtype}"
        )

    qweight = quantized.qweight
    scales = quantized.scales

    if device is not None:
        qweight = qweight.to(device)
        scales = scales.to(device)

    weight = (
        qweight.to(torch.float32)
        * scales.to(torch.float32).unsqueeze(1)
    )

    return weight.to(dtype)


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
    """Return basic reconstruction metrics."""
    original_cpu = original.detach().cpu()
    a = original_cpu.to(torch.float32)
    b = reconstructed.detach().to(torch.float32).cpu()

    error = (a - b).abs()
    denom = a.abs().clamp_min(1e-12)

    cosine = torch.nn.functional.cosine_similarity(
        a.flatten().unsqueeze(0),
        b.flatten().unsqueeze(0),
        dim=1,
    ).item()

    return {
        "max_abs_error": float(error.max().item()),
        "mean_abs_error": float(error.mean().item()),
        "rmse": float(torch.sqrt(torch.mean(error.square())).item()),
        "mean_relative_abs_error": float((error / denom).mean().item()),
        "cosine_similarity": float(cosine),
        "original_bytes": float(
            original_cpu.numel() * original_cpu.element_size()
        ),
        "quantized_bytes": float(
            a.shape[0] * a.shape[1]  # INT8 qweight
            + a.shape[0] * 2        # FP16 scale per row
        ),
    }


def storage_summary(
    quantized: QuantizedEmbedding,
) -> dict[str, Any]:
    """Return physical-storage information for logging/checking."""
    dense_bf16_bytes = (
        quantized.qweight.numel() * torch.tensor([], dtype=torch.bfloat16).element_size()
    )
    return {
        "shape": quantized.original_shape,
        "bits": quantized.bits,
        "scheme": quantized.scheme,
        "qweight_dtype": str(quantized.qweight.dtype),
        "scale_dtype": str(quantized.scales.dtype),
        "dense_bf16_bytes": dense_bf16_bytes,
        "quantized_bytes": quantized.stored_bytes,
        "ratio": quantized.stored_bytes / dense_bf16_bytes,
        "reduction": 1.0 - quantized.stored_bytes / dense_bf16_bytes,
    }
