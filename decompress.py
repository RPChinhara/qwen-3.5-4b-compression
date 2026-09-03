#!/usr/bin/env python3

"""Decompress a CS6013 checkpoint into a Hugging Face-compatible model."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import sys


_REPOSITORY_ROOT = Path(__file__).resolve().parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from urllib.parse import urlparse

from huggingface_hub import snapshot_download
from submission.compression.recipe import CompressionRecipe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decompress a CS6013 compressed checkpoint."
    )

    parser.add_argument(
        "--model_name",
        required=True,
        help="Base Hugging Face model name or local model path.",
    )

    parser.add_argument(
        "--checkpoint_path",
        required=True,
        help=(
            "Local compressed checkpoint, Hugging Face repository ID, "
            "or Hugging Face repository URL."
        ),
    )

    parser.add_argument(
        "--output_path",
        required=True,
        help="Output directory for the restored Hugging Face model.",
    )

    return parser.parse_args()


def resolve_checkpoint(checkpoint_path: str):
    """
    Resolve a local checkpoint or download a Hugging Face repository.

    Returns:
        (local_checkpoint_path, temporary_directory)
    """
    path = Path(checkpoint_path).expanduser()

    # Local checkpoint.
    if path.exists():
        return path.resolve(), None

    value = checkpoint_path.strip()

    # Convert a Hugging Face URL into a repository ID.
    if value.startswith(("https://", "http://")):
        parsed = urlparse(value)

        if parsed.netloc not in {
            "huggingface.co",
            "www.huggingface.co",
        }:
            raise ValueError(
                f"Unsupported checkpoint URL: {checkpoint_path}"
            )

        repo_id = parsed.path.strip("/")

        if repo_id.endswith(".git"):
            repo_id = repo_id[:-4]

    else:
        # Treat a non-local path as a Hugging Face repository ID.
        repo_id = value.rstrip("/")

    if not repo_id or "/" not in repo_id:
        raise ValueError(
            "checkpoint_path must be either:\n"
            "  - an existing local checkpoint path,\n"
            "  - a Hugging Face repository ID, or\n"
            "  - a Hugging Face repository URL."
        )

    temporary_directory = tempfile.TemporaryDirectory(
        prefix="cs6013_checkpoint_download_"
    )

    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=temporary_directory.name,
    )

    return Path(local_path), temporary_directory


def main() -> None:
    args = parse_args()

    checkpoint_path, temporary_directory = resolve_checkpoint(
        args.checkpoint_path
    )

    try:
        recipe = CompressionRecipe.from_default_config()

        recipe.restore(
            model_name=args.model_name,
            checkpoint_path=str(checkpoint_path),
            output_path=args.output_path,
        )

    finally:
        if temporary_directory is not None:
            temporary_directory.cleanup()


if __name__ == "__main__":
    main()