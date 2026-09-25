#!/usr/bin/env python3

"""Decompress a CS6013 checkpoint into a Hugging Face-compatible model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

# The evaluator may provide an unwritable HF_HOME, so use a
# writable machine-local temporary directory.
_HF_HOME = Path(tempfile.gettempdir()) / "qwen_compression_hf"
_HF_HOME.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(_HF_HOME)
os.environ["HF_HUB_CACHE"] = str(_HF_HOME / "hub")

_REPOSITORY_ROOT = Path(__file__).resolve().parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from urllib.parse import urlparse

from huggingface_hub import snapshot_download
from submission.compression.recipe import CompressionRecipe

BASE_MODEL_NAME = "Qwen/Qwen3.5-4B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decompress a CS6013 compressed checkpoint."
    )

    parser.add_argument(
        "--model_name",
        required=False,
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
        The local checkpoint path.
    """
    path = Path(checkpoint_path).expanduser()

    # Local checkpoint.
    if path.exists():
        return path.resolve()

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

    local_path = snapshot_download(
        repo_id=repo_id
    )

    return Path(local_path)


def main() -> None:
    args = parse_args()

    checkpoint_path = resolve_checkpoint(args.checkpoint_path)

    try:
        recipe = CompressionRecipe.from_default_config()

        recipe.restore(
            model_name=BASE_MODEL_NAME or args.model_name,
            checkpoint_path=str(checkpoint_path),
            output_path=args.output_path,
        )
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()