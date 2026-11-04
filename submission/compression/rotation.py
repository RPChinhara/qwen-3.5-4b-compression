"""Random orthogonal rotations that spread weight outliers before quantization.

Each dimension ``n`` gets a fixed rotation: flip signs, permute, then a
Walsh-Hadamard transform on blocks of the largest power of two dividing ``n``.
A Linear weight ``W`` is quantized as ``R_out @ W @ R_in.T`` and restored as
``R_out.T @ W' @ R_in``, which leaves the layer's function unchanged. The
signs and permutations are stored with the checkpoint, so restoring needs no
random number generator.
"""

from __future__ import annotations

import torch


SEED = 1234
SIGNS_NAME = "rotation.{}.signs"
ORDER_NAME = "rotation.{}.order"
# Present when only inputs rotate, so rows keep their meaning (ECQ steps per row).
INPUT_ONLY_NAME = "rotation.input_only"


def block_size(dimension: int) -> int:
    """Largest power of two dividing ``dimension``: 512 for 2560, 1024 for 9216."""
    return dimension & -dimension


def make_rotation(dimension: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Signs (int8, +-1) and a permutation (int64) for one dimension."""
    generator = torch.Generator().manual_seed(SEED + dimension)
    signs = torch.randint(0, 2, (dimension,), generator=generator).to(torch.int8) * 2 - 1
    order = torch.randperm(dimension, generator=generator)
    return signs.to(torch.int8), order


# Largest Hadamard factor applied as one matmul; a block of 2^k is the
# Kronecker product of factors of at most this size (Sylvester order).
_FACTOR = 128
_factors: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _sylvester(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (size, device, dtype)
    if key not in _factors:
        matrix = torch.ones(1, 1, dtype=torch.float64)
        while matrix.shape[0] < size:
            matrix = torch.cat([torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0)
        _factors[key] = matrix.to(device=device, dtype=dtype)
    return _factors[key]


def _hadamard(x: torch.Tensor, size: int) -> torch.Tensor:
    """
    Orthonormal Walsh-Hadamard transform over blocks of ``size`` on the last dim.

    ``H_(a c) = H_a (x) H_c``, so a block reshaped to ``(a, c)`` becomes
    ``H_a X H_c``: a few small matmuls instead of ``log2(size)`` passes.
    """
    shape = x.shape
    factors = []
    remaining = size
    while remaining > 1:
        factor = min(remaining, _FACTOR)
        factors.append(factor)
        remaining //= factor
    x = x.reshape(-1, *factors)
    for axis, factor in enumerate(factors, start=1):
        x = torch.movedim(
            torch.movedim(x, axis, -1) @ _sylvester(factor, x.device, x.dtype),
            -1,
            axis,
        )
    return x.reshape(shape) / size**0.5


def rotate(x: torch.Tensor, signs: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """``x @ R.T`` along the last dimension."""
    x = (x * signs.to(x.device, x.dtype))[..., order.to(x.device)]
    return _hadamard(x, block_size(x.shape[-1]))


def unrotate(x: torch.Tensor, signs: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """``x @ R`` along the last dimension, the inverse of :func:`rotate`."""
    x = _hadamard(x, block_size(x.shape[-1]))
    restored = torch.empty_like(x)
    restored[..., order.to(x.device)] = x
    return restored * signs.to(x.device, x.dtype)


class Rotations:
    """One rotation per dimension, built on first use."""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor] | None = None,
        *,
        input_only: bool = False,
    ) -> None:
        self._rotations: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.input_only = input_only or INPUT_ONLY_NAME in (tensors or {})
        for key, value in (tensors or {}).items():
            if key.startswith("rotation.") and key.endswith(".signs") and key != INPUT_ONLY_NAME:
                dimension = int(key.split(".")[1])
                self._rotations[dimension] = (value, tensors[ORDER_NAME.format(dimension)])

    def get(self, dimension: int) -> tuple[torch.Tensor, torch.Tensor]:
        if dimension not in self._rotations:
            self._rotations[dimension] = make_rotation(dimension)
        return self._rotations[dimension]

    def rotate_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """``R_out @ W @ R_in.T``, or ``W @ R_in.T`` when only inputs rotate."""
        rows, columns = weight.shape
        weight = rotate(weight, *self.get(columns))
        if self.input_only:
            return weight
        return rotate(weight.T, *self.get(rows)).T

    def unrotate_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """``R_out.T @ W' @ R_in``, the inverse of :meth:`rotate_weight`."""
        rows, columns = weight.shape
        if not self.input_only:
            weight = unrotate(weight.T, *self.get(rows)).T
        return unrotate(weight, *self.get(columns))

    def rotate_hessian(self, hessian: torch.Tensor) -> torch.Tensor:
        """``R_in @ H @ R_in.T`` for inputs ``x`` that the rotated weight sees as ``R_in x``."""
        signs, order = self.get(hessian.shape[0])
        hessian = rotate(hessian, signs, order)
        return rotate(hessian.T, signs, order).T

    def to(self, device: torch.device | str) -> "Rotations":
        """Keep the signs and permutations on ``device``, where the weights are."""
        self._rotations = {
            dimension: (signs.to(device), order.to(device))
            for dimension, (signs, order) in self._rotations.items()
        }
        return self

    def state_dict(self) -> dict[str, torch.Tensor]:
        tensors = {}
        for dimension, (signs, order) in self._rotations.items():
            tensors[SIGNS_NAME.format(dimension)] = signs.cpu()
            tensors[ORDER_NAME.format(dimension)] = order.cpu()
        if self.input_only:
            tensors[INPUT_ONLY_NAME] = torch.ones(1, dtype=torch.int8)
        return tensors
