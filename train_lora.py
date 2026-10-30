#!/usr/bin/env python3
"""Train LoRA adapters on the generated math transcripts.

Rerun the same command to resume from the last checkpoint. Afterwards, pick a
checkpoint with evaluation/select_adapter.py.
"""

from __future__ import annotations

from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(_REPOSITORY_ROOT), str(_REPOSITORY_ROOT / "evaluation")]

from cache_env import configure_hf_cache

configure_hf_cache()

from transformers import AutoTokenizer

from submission.compression.utils import configure_logging, load_settings
from submission.io.hf import HuggingFaceModelIO
from submission.recovery.transfer_learning import train_adapters


def main() -> None:
    settings = load_settings()
    configure_logging(settings.logging)

    tokenizer = AutoTokenizer.from_pretrained(
        settings.model.base_model,
        trust_remote_code=settings.model.trust_remote_code,
    )
    model = HuggingFaceModelIO(settings.model).load_model(
        settings.model.base_model
    )

    output_dir = train_adapters(model, tokenizer, settings)
    print(f"[lora] Adapters in {output_dir}")


if __name__ == "__main__":
    main()
