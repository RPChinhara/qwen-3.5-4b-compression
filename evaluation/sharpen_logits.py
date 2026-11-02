#!/usr/bin/env python3
"""Copy a restored model with every output logit multiplied by a factor.

The final RMSNorm feeds only the tied output head and applies ``1 + weight``,
so ``factor * (1 + weight) - 1`` scales all logits. That acts like sampling at
temperature ``1 / factor`` and shrinks a flat presence penalty by the same
factor. Other weight files are symlinked, not copied.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=float, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    weights, key = find_norm(source)

    for item in source.iterdir():
        if item != weights:
            (args.output / item.name).symlink_to(item)

    state_dict = load_file(weights)
    state_dict[key] = sharpened(state_dict[key], args.factor)
    save_file(state_dict, args.output / weights.name, metadata={"format": "pt"})

    print(f"Sharpened {key} by {args.factor}: {args.output}")


if __name__ == "__main__":
    main()
