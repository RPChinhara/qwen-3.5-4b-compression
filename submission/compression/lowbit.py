"""Low-bit weight codes stored directly, for checkpoints that skip GPTQ."""

from __future__ import annotations

from dataclasses import dataclass

import torch


# float16 cannot hold smaller scales, and a zero scale cannot divide.
MIN_SCALE = 1e-5


@dataclass(frozen=True)
class LowBitWeight:
    """One Linear weight: signed codes, and float16 scales per (row, group)."""

    codes: torch.Tensor
    scales: torch.Tensor
    # Set when layers differ; otherwise the checkpoint's bits apply.
    bits: int | None = None


def code_range(bits: int) -> tuple[int, int]:
    """Signed code limits, as GPTQ's zero point gives them: -2..1 at 2 bits."""
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def initial_scales(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
    scale_factor: float,
) -> torch.Tensor:
    """
    GPTQ's symmetric scale per (row, group), times ``scale_factor``.

    A factor of 1 matches GPTQ. Below 1, fewer weights round to zero, which
    costs size and lowers quantization error. Values are exact in float16, so
    the stored scales reproduce the trained ones.
    """
    rows, columns = weight.shape
    groups = (columns + group_size - 1) // group_size
    largest = torch.stack(
        [
            part.abs().amax(dim=1)
            for part in weight.split(group_size, dim=1)
        ],
        dim=1,
    )
    assert largest.shape == (rows, groups)

    scales = 2 * largest / ((1 << bits) - 1) * scale_factor

    return (
        scales.clamp_min(MIN_SCALE)
        .to(torch.float16)
        .to(torch.float32)
    )


def quantize_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    """Signed int8 codes of ``weight`` under fixed ``scales``."""
    low, high = code_range(bits)
    expanded = scales.repeat_interleave(group_size, dim=1)[:, :weight.shape[1]]
    return (weight / expanded).round().clamp(low, high).to(torch.int8)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed codes into uint8, keeping several codes per byte."""
    if bits not in (2, 4):
        raise ValueError(f"Low-bit codes support 2 or 4 bits, got {bits}")

    per_byte = 8 // bits
    unsigned = (codes.to(torch.int16) - code_range(bits)[0]).reshape(-1)
    pad = -unsigned.numel() % per_byte
    unsigned = torch.cat([unsigned, unsigned.new_zeros(pad)]).reshape(-1, per_byte)

    packed = unsigned.new_zeros(unsigned.shape[0])
    for index in range(per_byte):
        packed |= unsigned[:, index] << (bits * index)

    return packed.to(torch.uint8)


def unpack_codes(
    packed: torch.Tensor,
    shape: tuple[int, int],
    bits: int,
) -> torch.Tensor:
    """Inverse of :func:`pack_codes`."""
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    wide = packed.to(torch.int16)

    unsigned = torch.stack(
        [(wide >> (bits * index)) & mask for index in range(per_byte)],
        dim=1,
    ).reshape(-1)[:shape[0] * shape[1]]

    return (unsigned + code_range(bits)[0]).reshape(shape).to(torch.int8)


def dequantize_codes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Dense BF16 weight, identical to what training saw."""
    expanded = scales.float().repeat_interleave(group_size, dim=1)[:, :codes.shape[1]]
    return (codes.float() * expanded).to(torch.bfloat16)
