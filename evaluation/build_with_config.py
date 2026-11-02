#!/usr/bin/env python3
"""Compress with a named config and restore the result, without touching default.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from measure_checkpoint_bits import measure_bits
from submission.compression.recipe import CompressionRecipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Compressed directory")
    parser.add_argument("--restored", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    args = parser.parse_args()

    recipe = CompressionRecipe.from_default_config(args.config)

    recipe.compress(
        model_name=args.model,
        checkpoint_path=args.model,
        output_path=args.output,
    )
    recipe.restore(args.model, args.output, args.restored)

    print(f"[size] {measure_bits(args.output)}")


if __name__ == "__main__":
    main()
