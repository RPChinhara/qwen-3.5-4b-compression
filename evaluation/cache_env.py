"""Evaluation-local Hugging Face cache configuration."""

from __future__ import annotations

import os
from pathlib import Path


DEFAULT_HF_CACHE_HOME = Path("/home/rudrac/.cache/huggingface")


def configure_hf_cache() -> Path:
    """Point HF libraries at the writable evaluation cache."""
    cache_home = Path(
        os.environ.get(
            "EVALUATION_HF_CACHE_HOME",
            str(DEFAULT_HF_CACHE_HOME),
        )
    ).expanduser()

    env_paths = {
        "HF_HOME": cache_home,
        "HF_HUB_CACHE": cache_home / "hub",
        "HF_DATASETS_CACHE": cache_home / "datasets",
        "HF_MODULES_CACHE": cache_home / "modules",
        "TRANSFORMERS_CACHE": cache_home / "transformers",
        "HF_TOKEN_PATH": cache_home / "token",
    }
    for key, path in env_paths.items():
        os.environ[key] = str(path)

    return cache_home
