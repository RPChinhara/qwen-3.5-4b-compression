"""Convert a Hugging Face checkpoint to the compressed CS6013 checkpoint."""

from __future__ import annotations

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from submission.compression.recipe import CompressionRecipe


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str,
    sparsity: float | None = None,
) -> None:
    """Compress a Hugging Face model using the configured compression recipe."""
    recipe = CompressionRecipe.from_default_config()
    recipe.compress(
        model_name=model_name,
        output_path=output_path,
        sparsity=sparsity,
    )