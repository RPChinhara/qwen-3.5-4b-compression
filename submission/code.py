"""
Identity submission.

This submission performs **no compression**. It simply serializes the original
Hugging Face model's state_dict and later reconstructs the exact same model.

This is useful as a debugging baseline:

HF model
    ↓
torch.save(state_dict)
    ↓
torch.load(state_dict)
    ↓
HF model

If this submission fails evaluation, then the problem lies outside the
compression algorithm (e.g. evaluation settings, prompting, answer parsing,
generation parameters, etc.).
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str,
    sparsity: float = 0.5,
) -> None:
    """
    Save the original model without any modification.

    Parameters
    ----------
    model_name
        Hugging Face model ID or local checkpoint.

    output_path
        Destination file. The evaluator passes a `.pt` filename.

    sparsity
        Ignored. Present only because the evaluator always passes it.
    """

    _ = sparsity

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    checkpoint = {
        "model_name": model_name,
        "state_dict": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
        },
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str,
    output_path: str,
) -> None:
    """
    Restore the original model exactly.

    Parameters
    ----------
    model_name
        Original Hugging Face model.

    checkpoint_path
        Path to the checkpoint produced by
        convert_from_hf_checkpoint().

    output_path
        Directory where the restored Hugging Face model is written.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    model.load_state_dict(checkpoint["state_dict"], strict=True)

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(out)