#!/usr/bin/env python3
"""Export a dense GPTQ czip checkpoint as the starting state for QAT.

Writes each layer's dequantized weight, per-(row, group) scales and bits, which
qat.init_file reads. Build the checkpoint with gptq.act_group_aware off, so its
groups are the contiguous columns QAT assumes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from safetensors.torch import save_file
import torch

from submission.compression.gptq import load_quantized_model
from submission.compression.lowbit import code_range
from submission.compression.recipe import CompressionRecipe
from submission.compression.vocab_embedding import unpack_vocab_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from gptqmodel.nn_modules.qlinear.torch import TorchLinear

    settings = CompressionRecipe.from_default_config(args.config).settings
    group_size = settings.gptq.group_size
    tensors: dict[str, torch.Tensor] = {}

    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        unpack_vocab_checkpoint(args.checkpoint, directory)
        model = load_quantized_model(directory, settings)

        for name, module in model.model.named_modules():
            if not isinstance(module, TorchLinear):
                continue

            columns = module.in_features
            expected = torch.arange(columns) // group_size
            if not torch.equal(module.g_idx.long().cpu()[:columns], expected):
                raise ValueError(f"{name}: groups are not contiguous")

            weight = module.dequantize_weight().T.detach().float().cpu()
            scales = module.scales.T.detach().float().cpu()

            low, high = code_range(module.bits)
            codes = weight / scales.repeat_interleave(group_size, dim=1)[:, :columns]
            # BF16 weights land up to about 0.03 off the grid at large codes.
            if codes.min() < low - 0.05 or codes.max() > high + 0.05:
                raise ValueError(f"{name}: codes outside {low}..{high}")
            if (codes - codes.round()).abs().max() > 0.05:
                raise ValueError(f"{name}: weights are off the scale grid")

            tensors[f"{name}.weight"] = weight.contiguous()
            tensors[f"{name}.scales"] = scales.contiguous()
            tensors[f"{name}.bits"] = torch.tensor([module.bits], dtype=torch.int64)

    save_file(tensors, args.output)
    bits = [int(value.item()) for key, value in tensors.items() if key.endswith(".bits")]
    print(f"[init] {len(bits)} layers, bits {sorted(set(bits))}: {args.output}")


if __name__ == "__main__":
    main()
