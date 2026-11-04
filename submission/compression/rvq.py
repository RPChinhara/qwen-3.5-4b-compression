"""Residual vector quantization of Linear weights, for the 10% ablation.

Each row is divided by its RMS and cut into vectors of ``dimension`` columns.
Stage 1 replaces every vector by its nearest of ``codebook_size`` centroids;
each later stage quantizes what the earlier ones left. Distances weight each
coordinate by the importance of its weight (input Hessian diagonal times row
Fisher), so k-means spends its centroids where KL is most sensitive.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .lowbit import MIN_SCALE


ASSIGN_BATCH = 1 << 18


@dataclass(frozen=True)
class ResidualCodes:
    """Indices (stages, rows, columns // dimension), codebooks (stages, size, dimension), row scales."""

    indices: torch.Tensor
    codebooks: torch.Tensor
    scales: torch.Tensor

    def dequantize(self) -> torch.Tensor:
        stages, rows, vectors = self.indices.shape
        dimension = self.codebooks.shape[2]
        total = torch.zeros(rows * vectors, dimension, device=self.codebooks.device)
        for stage in range(stages):
            total += self.codebooks[stage].float()[self.indices[stage].reshape(-1).long()]
        return total.reshape(rows, vectors * dimension) * self.scales.float()[:, None]


def _assign(vectors: torch.Tensor, weights: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    """Nearest centroid under ``sum_k w_k (x_k - c_k)^2``."""
    indices = []
    for start in range(0, vectors.shape[0], ASSIGN_BATCH):
        x = vectors[start:start + ASSIGN_BATCH]
        w = weights[start:start + ASSIGN_BATCH]
        distance = w @ codebook.square().T - 2 * (w * x) @ codebook.T
        indices.append(distance.argmin(dim=1))
    return torch.cat(indices)


def _kmeans(
    vectors: torch.Tensor,
    weights: torch.Tensor,
    size: int,
    iterations: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    start = torch.randperm(vectors.shape[0], generator=generator)[:size].to(vectors.device)
    codebook = vectors[start].clone()
    for _ in range(iterations):
        indices = _assign(vectors, weights, codebook)
        numerator = torch.zeros_like(codebook).index_add_(0, indices, weights * vectors)
        denominator = torch.zeros_like(codebook).index_add_(0, indices, weights)
        filled = denominator > 0
        codebook[filled] = numerator[filled] / denominator[filled]
    return codebook, _assign(vectors, weights, codebook)


@torch.no_grad()
def rvq_quantize(
    weight: torch.Tensor,
    column_importance: torch.Tensor,
    row_importance: torch.Tensor,
    *,
    dimension: int = 8,
    stages: int = 2,
    codebook_size: int = 256,
    iterations: int = 25,
    seed: int = 0,
) -> ResidualCodes:
    rows, columns = weight.shape
    if columns % dimension:
        raise ValueError(f"{columns} columns do not split into vectors of {dimension}")

    weight = weight.float()
    scales = weight.square().mean(dim=1).sqrt().clamp_min(MIN_SCALE).to(torch.float16)
    normalized = weight / scales.float()[:, None]
    # A normalized row's error counts scale^2 times in the original.
    importance = (
        row_importance.float()[:, None] * scales.float()[:, None].square()
        * column_importance.float()[None, :]
    )
    vectors = normalized.reshape(-1, dimension)
    weights = importance.reshape(-1, dimension).clamp_min(1e-30)
    weights = weights / weights.mean()

    generator = torch.Generator().manual_seed(seed)
    residual = vectors.clone()
    codebooks, indices = [], []
    for _ in range(stages):
        codebook, index = _kmeans(residual, weights, codebook_size, iterations, generator)
        residual -= codebook[index]
        codebooks.append(codebook.to(torch.float16))
        indices.append(index.reshape(rows, columns // dimension).to(torch.uint8 if codebook_size <= 256 else torch.int16))

    return ResidualCodes(
        indices=torch.stack(indices),
        codebooks=torch.stack(codebooks),
        scales=scales,
    )
