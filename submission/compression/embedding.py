"""Embedding-only post-training quantization utilities.

Includes:
    * per-row symmetric INT8
    * groupwise symmetric INT4

The module is intentionally independent of Hugging Face/checkpoint code so the
quantization methods can be validated before integrating them into the
SparseGPT + GPTQ checkpoint format.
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


@dataclass(frozen=True)
class QuantizedEmbeddingINT4:
    """Compact groupwise symmetric INT4 embedding.

    qweight is packed: two signed 4-bit values per byte.
    scales contains one FP16 scale per group.
    """

    qweight_packed: torch.Tensor
    scales: torch.Tensor
    original_shape: tuple[int, int]
    original_dtype: torch.dtype
    group_size: int = 128
    bits: int = 4
    scheme: str = "groupwise_symmetric_int4"

    def __post_init__(self) -> None:
        if self.qweight_packed.dtype != torch.uint8:
            raise TypeError(
                "qweight_packed must be torch.uint8, "
                f"got {self.qweight_packed.dtype}"
            )
        if self.scales.dtype != torch.float16:
            raise TypeError(
                f"scales must be torch.float16, got {self.scales.dtype}"
            )
        if len(self.original_shape) != 2:
            raise ValueError("original_shape must be 2-D")
        rows, cols = self.original_shape
        if cols % self.group_size != 0:
            raise ValueError(
                f"embedding dimension {cols} must be divisible by "
                f"group_size={self.group_size}"
            )
        groups = rows * (cols // self.group_size)
        if self.scales.numel() != groups:
            raise ValueError(
                f"expected {groups} scales, got {self.scales.numel()}"
            )
        if self.qweight_packed.numel() != rows * cols // 2:
            raise ValueError("packed qweight has incorrect size")

    @property
    def stored_bytes(self) -> int:
        return (
            self.qweight_packed.numel()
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


def quantize_embedding_int4(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
    keep_on_cpu: bool = True,
) -> QuantizedEmbeddingINT4:
    """Quantize an embedding using groupwise symmetric packed INT4.

    Each group gets one FP16 scale. Values are quantized to signed
    [-7, 7]. Two 4-bit values are packed into one uint8 byte.

    This deliberately uses symmetric quantization first; it is a baseline
    experiment before trying asymmetric/groupwise schemes.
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
    if group_size <= 0 or group_size % 2:
        raise ValueError("group_size must be a positive even integer")

    rows, cols = weight.shape
    if cols % group_size != 0:
        raise ValueError(
            f"embedding dimension {cols} must be divisible by "
            f"group_size={group_size}"
        )

    work = weight.detach().to(device="cpu", dtype=torch.float32)
    groups_per_row = cols // group_size
    grouped = work.reshape(rows, groups_per_row, group_size)

    max_abs = grouped.abs().amax(dim=2)
    scales = max_abs / 7.0
    safe_scales = torch.where(
        scales > 0,
        scales,
        torch.ones_like(scales),
    )

    q = torch.round(grouped / safe_scales.unsqueeze(-1))
    q = q.clamp(-7, 7).to(torch.int8)

    # Encode signed [-7, 7] as unsigned nibbles.
    # Zero remains 0, -7..-1 become 9..15.
    encoded = q.to(torch.int16) & 0x0F
    encoded = encoded.reshape(rows, cols)

    low = encoded[:, 0::2]
    high = encoded[:, 1::2]
    packed = (low | (high << 4)).to(torch.uint8)

    scales = scales.to(torch.float16)

    if not keep_on_cpu:
        device = weight.device
        packed = packed.to(device)
        scales = scales.to(device)

    return QuantizedEmbeddingINT4(
        qweight_packed=packed,
        scales=scales.reshape(-1),
        original_shape=(rows, cols),
        original_dtype=weight.dtype,
        group_size=group_size,
    )


def dequantize_embedding_int4(
    quantized: QuantizedEmbeddingINT4,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Reconstruct a groupwise INT4 embedding."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported reconstruction dtype: {dtype}")

    packed = quantized.qweight_packed
    scales = quantized.scales

    if device is not None:
        packed = packed.to(device)
        scales = scales.to(device)

    rows, cols = quantized.original_shape
    groups_per_row = cols // quantized.group_size

    low = packed & 0x0F
    high = (packed >> 4) & 0x0F

    q0 = low.to(torch.int16)
    q1 = high.to(torch.int16)

    # Decode 4-bit unsigned representation back to signed values.
    q0 = torch.where(q0 >= 8, q0 - 16, q0)
    q1 = torch.where(q1 >= 8, q1 - 16, q1)

    q = torch.empty(
        rows,
        cols,
        dtype=torch.int8,
        device=packed.device,
    )
    q[:, 0::2] = q0.to(torch.int8)
    q[:, 1::2] = q1.to(torch.int8)

    q = q.reshape(rows, groups_per_row, quantized.group_size)
    scale = scales.to(torch.float32).reshape(rows, groups_per_row, 1)

    return (q.to(torch.float32) * scale).reshape(rows, cols).to(dtype)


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


def storage_summary(
    quantized: QuantizedEmbedding | QuantizedEmbeddingINT4,
) -> dict[str, Any]:
    """Return physical-storage information."""
    dense_bf16_bytes = (
        quantized.qweight.numel() * 2
        if isinstance(quantized, QuantizedEmbedding)
        else (
            quantized.qweight_packed.numel() * 4
            + quantized.scales.numel() * 0
        )
    )

    if isinstance(quantized, QuantizedEmbedding):
        quantized_bytes = quantized.stored_bytes
        qdtype = str(quantized.qweight.dtype)
        scheme = quantized.scheme
    else:
        # qweight_packed contains 2 values/byte, so 4 bits/value.
        quantized_bytes = quantized.stored_bytes
        dense_bf16_bytes = (
            quantized.original_shape[0]
            * quantized.original_shape[1]
            * 2
        )
        qdtype = str(quantized.qweight_packed.dtype)
        scheme = quantized.scheme

    return {
        "shape": quantized.original_shape,
        "bits": quantized.bits,
        "scheme": scheme,
        "qweight_dtype": qdtype,
        "scale_dtype": str(quantized.scales.dtype),
        "dense_bf16_bytes": dense_bf16_bytes,
        "quantized_bytes": quantized_bytes,
        "ratio": quantized_bytes / dense_bf16_bytes,
        "reduction": 1.0 - quantized_bytes / dense_bf16_bytes,
    }
