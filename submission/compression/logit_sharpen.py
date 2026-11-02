"""Multiply every output logit by a factor through the final norm.

The final RMSNorm feeds only the tied output head and applies ``1 + weight``,
so ``factor * (1 + weight) - 1`` scales all logits. That acts like sampling at
temperature ``1 / factor`` and shrinks a flat presence penalty by the same
factor. Only the bytes of the norm change.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct

from safetensors import safe_open
import torch


NORM_NAMES = ("model.language_model.norm.weight", "model.norm.weight")


def sharpened(weight: torch.Tensor, factor: float) -> torch.Tensor:
    """The norm weight whose ``1 + weight`` is ``factor`` times the original."""
    return (factor * (1.0 + weight.float()) - 1.0).to(weight.dtype)


def find_norm(directory: Path) -> tuple[Path, str]:
    """The weight file and key of the final text norm."""
    matches = []

    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(path, framework="pt") as file:
            matches += [(path, key) for key in file.keys() if key in NORM_NAMES]

    if len(matches) != 1:
        raise ValueError(f"Expected one final norm, found {matches}")

    return matches[0]


def patch_norm(weights: Path, factor: float) -> str:
    """Sharpen the bfloat16 final norm of a safetensors file in place."""
    with weights.open("r+b") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_size))
        keys = [key for key in header if key in NORM_NAMES]

        if len(keys) != 1:
            raise ValueError(f"Expected one final norm, found {keys}")

        entry = header[keys[0]]

        if entry["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 norm, found {entry['dtype']}")

        start, end = entry["data_offsets"]
        file.seek(8 + header_size + start)
        raw = bytearray(file.read(end - start))
        weight = torch.frombuffer(raw, dtype=torch.bfloat16).clone()
        file.seek(8 + header_size + start)
        file.write(sharpened(weight, factor).view(torch.uint16).numpy().tobytes())

    return keys[0]


def sharpen_checkpoint(directory: str | Path, factor: float) -> str:
    """Sharpen a saved safetensors checkpoint, which may hold several shards."""
    weights, _ = find_norm(Path(directory))
    return patch_norm(weights, factor)
