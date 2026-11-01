"""Evaluator entry points with a lossless CS6013 CZIP wrapper.

The existing CompressionRecipe remains responsible for all pruning/quantization
and HF restoration. CZIP wraps the serialized recipe checkpoint bytes without
changing their contents.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
import sys
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from submission.compression.recipe import CompressionRecipe
from submission.io.czip import decompress_czip, write_czip

def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str | Path,
    sparsity: float | None = None,
) -> None:
    """Compress as usual, then losslessly wrap the checkpoint in model.czip."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(
            f"Output directory must be absent or empty: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    # Keep the recipe's checkpoint serialization untouched; only wrap its bytes.
    fd, temporary_name = tempfile.mkstemp(
        prefix="cs6013_checkpoint_", suffix=".pt", dir=str(destination.parent)
    )
    os.close(fd)
    temporary_checkpoint = Path(temporary_name)
    try:
        recipe = CompressionRecipe.from_default_config()
        recipe.compress(
            model_name=model_name,
            checkpoint_path=model_name,
            output_path=temporary_checkpoint,
            sparsity=sparsity,
        )
        czip_path = destination / "model.czip"
        write_czip(temporary_checkpoint, czip_path)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        temporary_checkpoint.unlink(missing_ok=True)


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str | Path,
    output_path: str | Path,
) -> None:
    """Decode model.czip to a temporary .pt and use the existing restore path."""
    source = Path(checkpoint_path)
    if source.is_dir():
        czip_path = source / "model.czip"
    elif source.suffix.lower() == ".czip":
        czip_path = source
    else:
        # Backward compatibility: allow the original unwrapped checkpoint.
        recipe = CompressionRecipe.from_default_config()
        recipe.restore(
            model_name=model_name,
            checkpoint_path=source,
            output_path=output_path,
        )
        return

    if not czip_path.is_file():
        raise FileNotFoundError(f"CZIP checkpoint not found: {czip_path}")

    with tempfile.TemporaryDirectory(prefix="cs6013_decode_") as temp_dir:
        decoded_checkpoint = Path(temp_dir) / "compressed_checkpoint.pt"
        decompress_czip(czip_path, decoded_checkpoint)
        recipe = CompressionRecipe.from_default_config()
        recipe.restore(
            model_name=model_name,
            checkpoint_path=decoded_checkpoint,
            output_path=output_path,
        )
