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
    output_path: str,
    sparsity: float | None = None,
) -> None:
    """Load the configured recipe and compress a Hugging Face checkpoint."""
    CompressionRecipe.from_default_config().compress(model_name, output_path, sparsity)


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """Load the configured recipe and restore its compressed checkpoint."""
    CompressionRecipe.from_default_config().restore(
        model_name, checkpoint_path, output_path
    )
