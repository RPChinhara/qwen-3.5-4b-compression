"""Per-layer vector quantization of Linear weights, stored as codebook indices.

Each row is normalized by its RMS and cut into vectors of ``group_size``
columns. Every vector is replaced by the index of its nearest k-means centroid.
Codes are close to uniform, so DEFLATE cannot shrink them: they are bit-packed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .lowbit import MIN_SCALE


# Bounds k-means memory; the largest layers have about 3M vectors.
MAX_TRAINING_VECTORS = 4_000_000
ASSIGN_BATCH_VECTORS = 200_000


@dataclass(frozen=True)
class VectorWeight:
    """One Linear weight: indices, a float16 codebook, float16 row scales."""

    codes: torch.Tensor
    codebook: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, int]


def _nearest(vectors: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            torch.cdist(batch, codebook).argmin(dim=1)
            for batch in vectors.split(ASSIGN_BATCH_VECTORS)
        ]
    )


def fit_vector_weight(
    weight: torch.Tensor,
    *,
    code_bits: int,
    group_size: int,
    iterations: int,
    seed: int,
) -> VectorWeight:
    """Fit a codebook to ``weight`` and return its stored form."""
    rows, columns = weight.shape

    # Values are exact in float16, so decoding uses the scales fitted here.
    scales = (
        weight.pow(2)
        .mean(dim=1)
        .sqrt()
        .clamp_min(MIN_SCALE)
        .to(torch.float16)
        .to(torch.float32)
    )

    # Columns beyond the last full vector are padded with zeros.
    vectors = F.pad(
        weight / scales[:, None],
        (0, -columns % group_size),
    ).reshape(-1, group_size)

    generator = torch.Generator(device=weight.device).manual_seed(seed)
    training = vectors[
        torch.randperm(
            vectors.shape[0],
            device=weight.device,
            generator=generator,
        )[:MAX_TRAINING_VECTORS]
    ]

    # A layer with fewer vectors than entries keeps a smaller codebook.
    codebook = training[:1 << code_bits].clone()

    for _ in range(iterations):
        assigned = _nearest(training, codebook)
        counts = torch.bincount(assigned, minlength=codebook.shape[0])
        totals = torch.zeros_like(codebook).index_add_(0, assigned, training)

        # An entry that lost all its vectors keeps its previous value.
        used = counts > 0
        codebook[used] = totals[used] / counts[used, None]

    codebook = codebook.to(torch.float16)

    return VectorWeight(
        codes=_nearest(vectors, codebook.float()).to(torch.int32).cpu(),
        codebook=codebook.cpu(),
        scales=scales.to(torch.float16).cpu(),
        shape=(rows, columns),
    )


def dequantize_vectors(weight: VectorWeight) -> torch.Tensor:
    """Dense BF16 weight, as the checkpoint restores it."""
    rows, columns = weight.shape
    decoded = weight.codebook.float()[weight.codes.long()].reshape(rows, -1)

    return (decoded[:, :columns] * weight.scales.float()[:, None]).to(torch.bfloat16)


def pack_vector_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack indices into uint8 at exactly ``bits`` bits each."""
    values = codes.numpy().astype(np.uint32)
    positions = np.arange(bits, dtype=np.uint32)
    matrix = ((values[:, None] >> positions) & 1).astype(np.uint8)

    return torch.from_numpy(np.packbits(matrix.reshape(-1), bitorder="little"))


def unpack_vector_codes(
    packed: torch.Tensor,
    count: int,
    bits: int,
) -> torch.Tensor:
    """Inverse of :func:`pack_vector_codes`."""
    matrix = np.unpackbits(
        packed.numpy(),
        count=count * bits,
        bitorder="little",
    ).reshape(count, bits)
    positions = np.arange(bits, dtype=np.uint32)

    return torch.from_numpy(
        (matrix.astype(np.uint32) << positions).sum(axis=1).astype(np.int32)
    )
