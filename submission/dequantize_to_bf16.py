"""Restore a compressed CS6013 checkpoint to a BF16 Hugging Face model."""

from __future__ import annotations

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from submission.compression.recipe import CompressionRecipe


def dequantize_to_bf16(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Restore a compressed checkpoint to a BF16 Hugging Face model."""
    recipe = CompressionRecipe.from_default_config()
    recipe.restore(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
    )