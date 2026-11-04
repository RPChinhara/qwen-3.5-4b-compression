"""QTIP-style trellis-coded quantization of Linear weights.

A bitshift trellis with ``state_bits`` of state emits one weight per
``bits`` input bits: the state shifts left by ``bits`` and takes the new bits,
and the weight is a fixed pseudo-Gaussian value of the state (QTIP's "1MAD"
code: an LCG of the state, its four bytes summed). Viterbi picks the bit
sequence whose values best match a row segment, so ``bits`` per weight buys
the accuracy of a codebook with ``2 ** state_bits`` entries. Rows are scaled
to unit RMS first; weights should be incoherent (Hadamard-rotated), as QTIP
assumes, so they look Gaussian.

Segments of ``length`` columns are coded independently, each storing its
path as ``length * bits`` bits after a start state of ``state_bits`` bits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .lowbit import MIN_SCALE


_LCG_MULTIPLIER = 34038481
_LCG_INCREMENT = 76625530


def state_values(state_bits: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Pseudo-Gaussian value of every state, normalized to zero mean, unit variance."""
    states = torch.arange(1 << state_bits, dtype=torch.int64, device=device)
    mixed = (states * _LCG_MULTIPLIER + _LCG_INCREMENT) & 0xFFFFFFFF
    total = sum(((mixed >> (8 * index)) & 0xFF) for index in range(4)).float()
    return (total - total.mean()) / total.std()


@dataclass(frozen=True)
class TrellisCodes:
    """Start states (rows, segments), per-step input bits (rows, columns), row scales."""

    starts: torch.Tensor
    steps: torch.Tensor
    scales: torch.Tensor
    state_bits: int
    bits: int

    def dequantize(self) -> torch.Tensor:
        values = state_values(self.state_bits, self.steps.device)
        rows, columns = self.steps.shape
        segments = self.starts.shape[1]
        length = columns // segments
        mask = (1 << self.state_bits) - 1
        state = self.starts.long()
        out = torch.empty(rows, columns, device=self.steps.device)
        steps = self.steps.long().reshape(rows, segments, length)
        for index in range(length):
            state = ((state << self.bits) | steps[:, :, index]) & mask
            out.view(rows, segments, length)[:, :, index] = values[state]
        return out * self.scales.float()[:, None]


@torch.no_grad()
def trellis_quantize(
    weight: torch.Tensor,
    column_importance: torch.Tensor | None = None,
    *,
    bits: int = 2,
    state_bits: int = 12,
    length: int = 128,
    batch: int = 4096,
) -> TrellisCodes:
    """
    Viterbi-encode each ``length``-column segment of every row.

    ``column_importance`` weights each position's squared error (for example
    the input Hessian diagonal); the start state is free and stored.
    """
    rows, columns = weight.shape
    if columns % length:
        raise ValueError(f"{columns} columns do not split into segments of {length}")

    device = weight.device
    weight = weight.float()
    scales = weight.square().mean(dim=1).sqrt().clamp_min(MIN_SCALE).to(torch.float16)
    target = (weight / scales.float()[:, None]).reshape(-1, length)
    importance = (
        torch.ones(columns, device=device)
        if column_importance is None
        else column_importance.float().to(device) / column_importance.float().mean()
    ).reshape(-1, length).repeat(rows, 1)

    values = state_values(state_bits, device)
    count = 1 << state_bits
    shift = state_bits - bits
    # Predecessors of state s: (s >> bits) | (p << shift) for p in 0..2^bits-1.
    predecessors = (
        (torch.arange(count, device=device)[:, None] >> bits)
        | (torch.arange(1 << bits, device=device)[None, :] << shift)
    )

    starts = torch.empty(target.shape[0], dtype=torch.int64, device=device)
    path_bits = torch.empty(target.shape[0], length, dtype=torch.uint8, device=device)

    for first in range(0, target.shape[0], batch):
        x = target[first:first + batch]
        w = importance[first:first + batch]
        n = x.shape[0]
        # Any start state; the first emitted value is a successor of it, so
        # cost after step 0 is the value error of every state.
        cost = w[:, :1] * (values[None, :] - x[:, :1]).square()
        back = torch.empty(n, length, count, dtype=torch.uint8, device=device)
        for index in range(1, length):
            candidates = cost[:, predecessors]  # (n, count, 2^bits)
            best, choice = candidates.min(dim=2)
            back[:, index] = choice.to(torch.uint8)
            cost = best + w[:, index:index + 1] * (values[None, :] - x[:, index:index + 1]).square()
        state = cost.argmin(dim=1)
        for index in range(length - 1, 0, -1):
            path_bits[first:first + n, index] = (state & ((1 << bits) - 1)).to(torch.uint8)
            choice = back[torch.arange(n, device=device), index, state].long()
            state = predecessors[state, choice]
        path_bits[first:first + n, 0] = (state & ((1 << bits) - 1)).to(torch.uint8)
        # The state before step 0 has this state's high bits; its own low
        # bits are free, so store the state at step 0 shifted right.
        starts[first:first + n] = state >> bits | 0

    segments = columns // length
    return TrellisCodes(
        starts=starts.reshape(rows, segments).to(torch.int32),
        steps=path_bits.reshape(rows, columns),
        scales=scales,
        state_bits=state_bits,
        bits=bits,
    )


@torch.no_grad()
def trellis_ldlq(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int = 2,
    state_bits: int = 12,
    length: int = 128,
    damping: float = 0.01,
) -> tuple[TrellisCodes, torch.Tensor]:
    """
    QTIP's BlockLDLQ: trellis-code each block of ``length`` columns, then
    spread its error over later columns as GPTQ does per column.

    With ``U`` the upper Cholesky factor of the damped inverse Hessian, block
    ``b``'s error ``E`` moves later columns by ``E U_bb^-1 U_b,rest``. Row
    scales are fixed from the whole weight first. Returns the codes and the
    dequantized weight.
    """
    weight = weight.float().clone()
    hessian = hessian.float().clone()
    rows, columns = weight.shape
    dead = hessian.diagonal() == 0
    hessian[dead, dead] = 1
    weight[:, dead] = 0
    hessian.diagonal().add_(damping * hessian.diagonal().mean())
    upper = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)),
        upper=True,
    )

    scales = weight.square().mean(dim=1).sqrt().clamp_min(MIN_SCALE).to(torch.float16)
    values = state_values(state_bits, weight.device)
    starts, steps = [], []
    quantized = torch.empty_like(weight)

    for start in range(0, columns, length):
        end = start + length
        block = weight[:, start:end] / scales.float()[:, None]
        codes = trellis_quantize(
            block,
            1 / upper.diagonal()[start:end].square(),
            bits=bits,
            state_bits=state_bits,
            length=length,
        )
        # Codes carry their own unit scale; use the shared row scale instead.
        codes = TrellisCodes(codes.starts, codes.steps, torch.ones_like(scales), state_bits, bits)
        quantized[:, start:end] = codes.dequantize() * scales.float()[:, None]
        error = weight[:, start:end] - quantized[:, start:end]
        weight[:, end:] -= torch.linalg.solve_triangular(
            upper[start:end, start:end], error.T, upper=True, left=True
        ).T @ upper[start:end, end:] if end < columns else 0
        starts.append(codes.starts)
        steps.append(codes.steps)

    del values
    return (
        TrellisCodes(torch.cat(starts, dim=1), torch.cat(steps, dim=1), scales, state_bits, bits),
        quantized,
    )
