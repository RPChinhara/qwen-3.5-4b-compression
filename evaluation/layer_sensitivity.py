#!/usr/bin/env python3
"""Rank layers by how much 2-bit quantizing each one alone changes the logits.

Every quantized layer is rounded by itself, then KL against the unmodified model
is measured on transcripts. The result guides per-layer bit allocation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from submission.compression.gptq import repair_triton_autotuners
from submission.compression.lowbit import dequantize_codes, initial_scales, quantize_codes
from submission.compression.utils import load_settings
from submission.recovery.qat import quantized_modules
from submission.recovery.transfer_learning import (
    SEED,
    build_samples,
    load_transcripts,
    merge_adapter,
    select_loss_positions,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--loss-positions", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=4000)
    parser.add_argument("--bits", type=int, default=2)
    parser.add_argument("--layers", type=int, default=None, help="Limit, for smoke tests")
    args = parser.parse_args()

    settings = load_settings()
    base = settings.model.base_model

    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = merge_adapter(model, Path(settings.finetune.adapter_path))
    model.eval()
    model.config.use_cache = False
    repair_triton_autotuners()

    # dev.jsonl has no transcripts, so use the end of the training set.
    rows = load_transcripts(_REPOSITORY_ROOT / "datasets/math_transcripts/train.jsonl")[-200:]
    samples = build_samples(
        rows,
        tokenizer,
        settings.calibration.chat_instruction,
        args.max_length,
    )[:args.samples]
    stop_token_ids = [
        tokenizer.convert_tokens_to_ids("</think>"),
        tokenizer.eos_token_id,
    ]

    device = model.get_input_embeddings().weight.device
    batches = []

    for index, sample in enumerate(samples):
        positions = select_loss_positions(
            sample,
            args.loss_positions,
            stop_token_ids,
            SEED + index,
        )
        batches.append(
            (
                torch.from_numpy(sample.input_ids)[None].to(device),
                torch.from_numpy(positions).to(device),
            )
        )

    def logits_of(input_ids, positions) -> torch.Tensor:
        return model(
            input_ids=input_ids,
            logits_to_keep=positions,
        ).logits[0].float().log_softmax(dim=-1)

    results = []

    with torch.no_grad():
        references = [logits_of(*batch) for batch in batches]

        modules = list(quantized_modules(model).items())[:args.layers]

        for index, (name, module) in enumerate(modules, start=1):
            original = module.weight.data.clone()
            weight = original.float()
            scales = initial_scales(weight, args.bits, 128, 0.85)
            module.weight.data = dequantize_codes(
                quantize_codes(weight, scales, args.bits, 128),
                scales,
                128,
            )

            total = 0.0

            for batch, reference in zip(batches, references):
                total += F.kl_div(
                    logits_of(*batch),
                    reference,
                    log_target=True,
                    reduction="batchmean",
                ).item()

            module.weight.data = original

            results.append(
                {
                    "layer": name,
                    "parameters": weight.numel(),
                    "kl": total / len(batches),
                }
            )
            print(f"{index}/{len(modules)} {name} kl {results[-1]['kl']:.5f}", flush=True)

    results.sort(key=lambda row: row["kl"] / row["parameters"], reverse=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
