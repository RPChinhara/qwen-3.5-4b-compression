#!/usr/bin/env python3

"""Compression entry point for the CS6013 project."""

from __future__ import annotations

import argparse

from pathlib import Path

import sys


_REPOSITORY_ROOT = Path(__file__).resolve().parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from submission.compression.recipe import CompressionRecipe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compress a Hugging Face model checkpoint."
    )

    parser.add_argument(
        "--model_name",
        required=True,
        help="Name of the base model used for compression.",
    )

    parser.add_argument(
        "--checkpoint_path",
        required=True,
        help="Path to the base model checkpoint.",
    )

    parser.add_argument(
        "--output_path",
        required=True,
        help="Path where the compressed checkpoint will be saved.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    recipe = CompressionRecipe.from_default_config()

    recipe.compress(
        model_name=args.model_name,
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()