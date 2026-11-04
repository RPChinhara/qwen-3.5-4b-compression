#!/usr/bin/env python3
"""ECQ, residual VQ and QTIP-style trellis codes on real layers, before training.

For each sampled layer (input-rotated), the KL proxy ``sum_r F_r e_r^T H e_r``
is measured for 2-bit GPTQ (groups of 128), RVQ at several rates, and trellis
codes with BlockLDLQ; each fixed-rate method is paired with ECQ per-row GPTQ
whose step factor is bisected until its DEFLATE size matches. Hessians and
Fisher come from build_quant_init.py's ``--cache``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import zlib

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from submission.compression.gptq import repair_triton_autotuners, transcript_calibration_ids
from submission.compression.hessian_gptq import (
    collect_hessians,
    collect_row_fisher,
    gptq_error_weight,
    gptq_quantize,
    hessian_key,
)
from submission.compression.lowbit import MIN_SCALE, pack_codes, pack_planes
from submission.compression.recipe import CompressionRecipe
from submission.compression.rotation import Rotations
from submission.compression.rvq import rvq_quantize
from submission.compression.trellis import trellis_ldlq
from submission.recovery.qat import quantized_modules
from submission.recovery.transfer_learning import merge_adapter


def deflate(tensor: torch.Tensor) -> int:
    return len(zlib.compress(tensor.cpu().numpy().tobytes(), 9))


def code_bytes(codes: torch.Tensor, scales: torch.Tensor, bits: int) -> int:
    codes = codes.cpu()
    planes = sum(deflate(plane) for plane in pack_planes(codes).values())
    packed = deflate(pack_codes(codes, bits)) if bits in (2, 4) else planes
    return min(packed, planes) + deflate(scales.to(torch.float16))


def proxy(error: torch.Tensor, hessian: torch.Tensor, fisher: torch.Tensor) -> float:
    return float(((error @ hessian) * error).sum(dim=1).mul(fisher).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--layers", default=r"layers\.(3|14|27)\.")
    parser.add_argument("--cache", type=Path, default=Path("models/temp/ablation/hessians_fisher.pt"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    settings = CompressionRecipe.from_default_config(args.config).settings
    base = settings.model.base_model
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model = merge_adapter(model, Path(settings.finetune.adapter_path)).eval()
    model.config.use_cache = False
    repair_triton_autotuners()
    hessians = torch.load(args.cache, mmap=True)["hessians"]
    fisher_cache = args.cache.with_name(args.cache.stem + "_fisher.pt")
    if fisher_cache.exists():
        fisher = torch.load(fisher_cache)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        calibration = transcript_calibration_ids(settings, tokenizer)
        fisher = collect_row_fisher(
            model,
            quantized_modules(model),
            (torch.tensor([ids[:2048]], device="cuda") for ids in calibration[:64]),
        )
        torch.save({key: value.cpu() for key, value in fisher.items()}, fisher_cache)
        torch.cuda.empty_cache()
    modules = {name: module for name, module in quantized_modules(model).items() if re.search(args.layers, name)}
    rotations = Rotations(input_only=True)

    def matched_ecq(weight, hessian, row_fisher, target):
        """ECQ GPTQ at the largest size not above ``target`` bytes."""
        columns = weight.shape[1]
        base_steps = (columns / (row_fisher.clamp_min(1e-30) * gptq_error_weight(hessian))).sqrt()
        lower, upper, best = 1e-12, 1e2, None
        for _ in range(16):
            t = (lower * upper) ** 0.5
            steps = (t * base_steps).clamp_min(MIN_SCALE).to(torch.float16).float()
            codes, scales = gptq_quantize(weight, hessian, bits=8, group_size=columns, row_scales=steps, act_order=True)
            size = code_bytes(codes, scales, 8)
            if size > target:
                lower = t
            else:
                upper, best = t, (proxy(weight - codes.float() * scales, hessian, row_fisher), size)
        return best

    results = []
    for name, module in modules.items():
        weight = rotations.rotate_weight(module.weight.detach().float().cuda())
        hessian = rotations.rotate_hessian(hessians[hessian_key(name)].float().cuda())
        row_fisher = fisher[name].float().cuda()
        count = weight.numel()
        row = {"layer": name, "weights": count}

        def record(label, error, size):
            row[label] = {"proxy": error, "bits_per_weight": size * 8 / count}

        codes, scales = gptq_quantize(weight, hessian, bits=2, group_size=128, act_order=True)
        size = code_bytes(codes, scales, 2)
        record("gptq2_g128", proxy(weight - codes.float() * scales.repeat_interleave(128, dim=1), hessian, row_fisher), size)
        record("ecq_at_gptq2", *matched_ecq(weight, hessian, row_fisher, size))

        for label, stage_bits in (("rvq_1x8", (8,)), ("rvq_1x12", (12,)), ("rvq_2x8", (8, 8))):
            codes_rvq = rvq_quantize(
                weight, hessian.diagonal(), row_fisher, dimension=8,
                stages=len(stage_bits), codebook_size=1 << stage_bits[0],
            )
            size = (
                sum(deflate(index) for index in codes_rvq.indices)
                + deflate(codes_rvq.codebooks) + deflate(codes_rvq.scales)
            )
            record(label, proxy(weight - codes_rvq.dequantize(), hessian, row_fisher), size)
            record(f"ecq_at_{label}", *matched_ecq(weight, hessian, row_fisher, size))

        trellis, restored = trellis_ldlq(weight, hessian, bits=2, state_bits=12)
        size = (
            deflate(pack_codes(trellis.steps.to(torch.int8) - 2, 2))
            + deflate(trellis.starts.to(torch.int16)) + deflate(trellis.scales)
        )
        record("trellis_2bit_ldlq", proxy(weight - restored, hessian, row_fisher), size)
        record("ecq_at_trellis", *matched_ecq(weight, hessian, row_fisher, size))

        results.append(row)
        print(
            f"[compare] {name}: " + " | ".join(
                f"{label} {value['proxy']:.4g} @ {value['bits_per_weight']:.3f}"
                for label, value in row.items() if isinstance(value, dict)
            ),
            flush=True,
        )

    if args.output:
        args.output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
