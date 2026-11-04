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
    # Set when the layer has one step per row; otherwise the checkpoint's group.
    group_size: int | None = None
    # Set for pruned MLP layers: kept rows (dim 0) or columns (dim 1) of the
    # full weight, which restores with zeros elsewhere.
    keep: torch.Tensor | None = None
    keep_dim: int = 0
    full_shape: tuple[int, int] | None = None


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


# Codes as planes: a zero bitmap, then for nonzero codes a sign bit, |code| - 1
# capped at 3 in 2 bits, and a byte for each |code| - 4 beyond the cap. At low
# entropy DEFLATE stores these near or below the codes' entropy, where packed
# nibbles cost 10-15% more: level 9 spends bits on short spurious matches.
PLANES = ("zero", "sign", "magnitude", "overflow")
_MAGNITUDE_CAP = 3


def _pack_bits(values: torch.Tensor, width: int) -> torch.Tensor:
    per_byte = 8 // width
    values = values.reshape(-1).to(torch.int16)
    pad = -values.numel() % per_byte
    values = torch.cat([values, values.new_zeros(pad)]).reshape(-1, per_byte)
    packed = values.new_zeros(values.shape[0])
    for index in range(per_byte):
        packed |= values[:, index] << (width * index)
    return packed.to(torch.uint8)


def _unpack_bits(packed: torch.Tensor, width: int, count: int) -> torch.Tensor:
    per_byte = 8 // width
    wide = packed.to(torch.int16)
    return torch.stack(
        [(wide >> (width * index)) & ((1 << width) - 1) for index in range(per_byte)],
        dim=1,
    ).reshape(-1)[:count]


def pack_planes(codes: torch.Tensor) -> dict[str, torch.Tensor]:
    """Signed codes as the four uint8 planes of :data:`PLANES`."""
    flat = codes.reshape(-1)
    nonzero = flat != 0
    values = flat[nonzero].to(torch.int16)
    magnitude = values.abs() - 1
    return {
        "zero": _pack_bits(nonzero, 1),
        "sign": _pack_bits(values < 0, 1),
        "magnitude": _pack_bits(magnitude.clamp(max=_MAGNITUDE_CAP), 2),
        "overflow": (magnitude[magnitude >= _MAGNITUDE_CAP] - _MAGNITUDE_CAP).to(torch.uint8),
    }


def unpack_planes(planes: dict[str, torch.Tensor], shape: tuple[int, int]) -> torch.Tensor:
    """Inverse of :func:`pack_planes`."""
    count = shape[0] * shape[1]
    nonzero = _unpack_bits(planes["zero"], 1, count).bool()
    total = int(nonzero.sum())
    magnitude = _unpack_bits(planes["magnitude"], 2, total)
    capped = magnitude == _MAGNITUDE_CAP
    magnitude[capped] += planes["overflow"].to(torch.int16)
    values = magnitude + 1
    values[_unpack_bits(planes["sign"], 1, total).bool()] *= -1
    codes = torch.zeros(count, dtype=torch.int8)
    codes[nonzero] = values.to(torch.int8)
    return codes.reshape(shape)
