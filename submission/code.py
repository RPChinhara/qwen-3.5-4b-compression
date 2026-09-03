"""Evaluator-compatible entry points for the CS6013 compression recipe."""

from __future__ import annotations

from pathlib import Path
import sys


_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from submission.compression.recipe import CompressionRecipe


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str | Path,
    sparsity: float | None = None,
) -> None:
    """
    Evaluator compatibility adapter.

    The evaluator's API provides:
        model_name  -> Hugging Face model ID
        output_path -> compressed checkpoint destination

    The current CompressionRecipe API additionally requires an explicit
    checkpoint_path, which is the same HF model ID in this evaluator.
    """
    recipe = CompressionRecipe.from_default_config()

    recipe.compress(
        model_name=model_name,
        checkpoint_path=model_name,
        output_path=output_path,
        sparsity=sparsity,
    )


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str | Path,
    output_path: str | Path,
) -> None:
    """
    Evaluator compatibility adapter for decompression.
    """
    recipe = CompressionRecipe.from_default_config()

    recipe.restore(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
    )
