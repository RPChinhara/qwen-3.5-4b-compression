#!/usr/bin/env python3
"""Build a QAT init with hessian_gptq.py: GPTQ from one full-precision pass.

The init holds what qat.init_file reads. ``--rotate`` quantizes in a
Hadamard-rotated basis (submission/compression/rotation.py), ``--input-only``
rotating only inputs. ``--ecq`` replaces the 2/4-bit layer list: every layer
gets 4-bit codes with one step per row at equal rate-distortion slope, sized
to ``--target-mb`` of codes and steps. ``--probe`` also writes the dense
weights the init restores to, for evaluation/kl_probe.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zlib

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from safetensors.torch import save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from submission.compression.gptq import repair_triton_autotuners, transcript_calibration_ids
from submission.compression.hessian_gptq import (
    collect_hessians,
    collect_row_fisher,
    ecq_row_scales,
    gptq_error_weight,
    gptq_quantize,
    hessian_key,
    mlp_neuron_keep,
    sequential_quantize,
    prune_compensate,
    quantize_layers,
)
from submission.compression.lowbit import pack_codes, pack_planes
from submission.compression.recipe import CompressionRecipe
from submission.compression.rotation import Rotations
from submission.recovery.qat import quantized_modules
from submission.recovery.transfer_learning import merge_adapter


def deflated_bytes(tensors: dict[str, torch.Tensor], group_size: int) -> int:
    """Codes and float16 scales, each deflated as czip would (code_layout auto)."""
    total = 0
    for key, scales in tensors.items():
        if not key.endswith(".scales"):
            continue
        name = key[: -len(".scales")]
        bits = int(tensors[f"{name}.bits"].item())
        weight = tensors[f"{name}.weight"]
        group = weight.shape[1] // scales.shape[1]
        codes = (weight / scales.repeat_interleave(group, dim=1)).round().to(torch.int8)
        planes = sum(len(zlib.compress(plane.numpy().tobytes(), 9)) for plane in pack_planes(codes).values())
        total += (
            min(planes, len(zlib.compress(pack_codes(codes, bits).numpy().tobytes(), 9)))
            if bits in (2, 4)
            else planes
        )
        total += len(zlib.compress(scales.to(torch.float16).numpy().tobytes(), 9))
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--input-only", action="store_true", help="Rotate only the input side")
    parser.add_argument("--ecq", action="store_true")
    # Code range only: ECQ codes are stored as planes, whose overflow bytes
    # hold large codes, so 8 avoids clipping rows with fine steps.
    parser.add_argument("--ecq-bits", type=int, default=8)
    parser.add_argument("--target-mb", type=float, default=795.0, help="ECQ codes and steps")
    parser.add_argument("--fisher-samples", type=int, default=64)
    parser.add_argument("--fisher-length", type=int, default=2048)
    parser.add_argument("--prune-neurons", type=int, default=0, help="MLP neurons to remove per layer")
    parser.add_argument("--scale-factor", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=None, help="Calibration samples, default from config")
    parser.add_argument("--probe", type=Path, help="Also write dense restored weights here")
    parser.add_argument("--layer-filter", default="", help="Regex on layer names, for smoke tests")
    parser.add_argument("--act-order", action="store_true", help="GPTQModel's act_group_aware order")
    parser.add_argument("--sequential", action="store_true", help="Layer by layer, from quantized inputs")
    parser.add_argument("--cache", type=Path, help="Load Hessians and Fisher from here, or save them")
    args = parser.parse_args()

    settings = CompressionRecipe.from_default_config(args.config).settings
    if args.samples:
        from dataclasses import replace
        settings = replace(settings, calibration=replace(settings.calibration, samples=args.samples))

    base = settings.model.base_model
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model = merge_adapter(model, Path(settings.finetune.adapter_path)).eval()
    model.config.use_cache = False
    repair_triton_autotuners()

    modules = quantized_modules(model)
    if args.layer_filter:
        import re
        modules = {name: module for name, module in modules.items() if re.search(args.layer_filter, name)}
    high = set(json.loads((settings.project_root / settings.gptq.high_bits_file).read_text()))
    layer_bits = {
        name: settings.gptq.high_bits if name in high else settings.gptq.bits
        for name in modules
    }

    calibration = transcript_calibration_ids(settings, tokenizer)
    print(f"[init] {len(calibration)} calibration samples, {sum(map(len, calibration))} tokens", flush=True)

    cached = torch.load(args.cache, mmap=True) if args.cache and args.cache.exists() else {}
    fisher_cache = args.cache.with_name(args.cache.stem + "_fisher.pt") if args.cache else None
    fisher = torch.load(fisher_cache) if fisher_cache and fisher_cache.exists() else None
    if (args.ecq or args.prune_neurons) and fisher is None:
        fisher = collect_row_fisher(
            model,
            modules,
            (
                torch.tensor([ids[: args.fisher_length]], device="cuda")
                for ids in calibration[: args.fisher_samples]
            ),
        )
        torch.cuda.empty_cache()
        if fisher_cache:
            torch.save({key: value.cpu() for key, value in fisher.items()}, fisher_cache)

    hessians = cached.get("hessians")
    if hessians is None:
        hessians = collect_hessians(
            model,
            modules,
            (torch.tensor([ids], device="cuda") for ids in calibration),
        )
    else:
        hessians = {key: value.cuda() for key, value in hessians.items()}
    if args.cache and not cached:
        torch.save({"hessians": {key: value.cpu() for key, value in hessians.items()}}, args.cache)
        print(f"[init] cached Hessians to {args.cache}", flush=True)
    if fisher is not None:
        fisher = {key: value.cuda() for key, value in fisher.items()}

    # Original-basis weights to quantize; pruned layers keep only their rows
    # (gate, up) or columns (down) of the kept neurons.
    weights = {name: module.weight.detach() for name, module in modules.items()}
    row_fisher = dict(fisher) if fisher is not None else {}
    keeps: dict[str, tuple[torch.Tensor, int]] = {}

    if args.prune_neurons:
        for name in modules:
            if not name.endswith("mlp.down_proj"):
                continue
            prefix = name[: -len("down_proj")]
            down_hessian = hessians[hessian_key(name)]
            keep = mlp_neuron_keep(
                weights[name],
                down_hessian,
                fisher[name],
                weights[name].shape[1] - args.prune_neurons,
            )
            weights[name] = prune_compensate(weights[name], down_hessian, keep).to(torch.bfloat16)
            keeps[name] = (keep, 1)
            for leaf in ("gate_proj", "up_proj"):
                weights[prefix + leaf] = weights[prefix + leaf][keep]
                row_fisher[prefix + leaf] = fisher[prefix + leaf][keep]
                keeps[prefix + leaf] = (keep, 0)
        print(f"[init] pruned {args.prune_neurons} neurons in {len(keeps) // 3} MLPs", flush=True)

    def hessian_for(name: str) -> torch.Tensor:
        hessian = hessians[hessian_key(name)]
        if name in keeps and keeps[name][1] == 1:
            keep = keeps[name][0]
            hessian = hessian[keep][:, keep]
        return hessian

    rotations = Rotations(input_only=args.input_only) if args.rotate else None
    row_scales = None

    if args.ecq:
        rotated, error_weights = {}, {}
        for name, weight in weights.items():
            weight = weight.float()
            hessian = hessian_for(name)
            if rotations is not None:
                weight = rotations.rotate_weight(weight)
                hessian = rotations.rotate_hessian(hessian)
                if not rotations.input_only:
                    # Rotated rows mix the original ones: diag(R F R^T).
                    row_fisher[name] = rotations.rotate_weight(
                        torch.diag(row_fisher[name])
                    ).diagonal().clone()
            rotated[name] = weight.to(torch.bfloat16)
            error_weights[name] = gptq_error_weight(hessian)
        row_scales, t = ecq_row_scales(
            rotated,
            row_fisher,
            error_weights,
            bits=args.ecq_bits,
            target_bytes=args.target_mb * 1e6,
        )
        del rotated
        layer_bits = {name: args.ecq_bits for name in modules}
        print(f"[init] ECQ t {t:.4g}", flush=True)

    if args.sequential:
        tensors = {}

        def quantize(name: str, hessian: torch.Tensor) -> torch.Tensor:
            """Quantize one layer from its sequential Hessian; return its restored weight."""
            module = modules[name]
            weight = weights[name].float()
            if name in keeps:
                keep, dimension = keeps[name]
                if dimension == 1:
                    weight = prune_compensate(module.weight.detach(), hessian, keep)
                    hessian = hessian[keep][:, keep]
            if rotations is not None:
                weight = rotations.rotate_weight(weight)
                hessian = rotations.rotate_hessian(hessian)
            steps = row_scales.get(name) if row_scales is not None else None
            codes, scales = gptq_quantize(
                weight,
                hessian,
                bits=layer_bits[name],
                group_size=settings.gptq.group_size,
                scale_factor=args.scale_factor,
                row_scales=None if steps is None else steps.to(weight.device),
                act_order=args.act_order,
            )
            dequantized = codes.float() * scales.repeat_interleave(codes.shape[1] // scales.shape[1], dim=1)
            tensors[f"{name}.weight"] = dequantized.cpu()
            tensors[f"{name}.scales"] = scales.cpu()
            tensors[f"{name}.bits"] = torch.tensor([layer_bits[name]], dtype=torch.int64)
            restored = rotations.unrotate_weight(dequantized) if rotations is not None else dequantized
            if name in keeps:
                keep, dimension = keeps[name]
                full = torch.zeros(tuple(module.weight.shape), device=restored.device)
                restored = full.index_copy(dimension, keep.to(restored.device), restored)
            return restored.to(module.weight.dtype)

        del hessians
        torch.cuda.empty_cache()
        sequential_quantize(
            model,
            model.get_submodule("model.layers"),
            modules,
            [torch.tensor([ids], device="cuda") for ids in calibration],
            quantize,
        )
        if rotations is not None:
            tensors.update(rotations.state_dict())
    else:
        tensors = quantize_layers(
            weights,
            hessian_for,
            layer_bits,
            group_size=settings.gptq.group_size,
            scale_factor=args.scale_factor,
            rotations=rotations,
            row_scales=row_scales,
            act_order=args.act_order,
        )
        del hessians

    for name, (keep, dimension) in keeps.items():
        tensors[f"{name}.keep"] = keep.to(torch.int32).cpu()
        tensors[f"{name}.keep_dim"] = torch.tensor([dimension], dtype=torch.int64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.output)
    size = deflated_bytes(tensors, settings.gptq.group_size)
    print(
        f"[init] {len(modules)} layers, rotate {args.rotate}, input only {args.input_only}, "
        f"ecq {args.ecq}, pruned {args.prune_neurons}, act order {args.act_order}, "
        f"sequential {args.sequential}, scale factor {args.scale_factor}, "
        f"codes+scales {size / 1e6:.1f} MB: {args.output}",
        flush=True,
    )

    if args.probe:
        dense = {}
        for name in modules:
            weight = tensors[f"{name}.weight"].cuda()
            if rotations is not None:
                weight = rotations.unrotate_weight(weight)
            if name in keeps:
                keep, dimension = keeps[name]
                full = torch.zeros(tuple(modules[name].weight.shape), device=weight.device)
                weight = full.index_copy(dimension, keep.to(weight.device), weight)
            dense[f"{name}.weight"] = weight.to(torch.bfloat16).cpu()
        save_file(dense, args.probe)
        print(f"[init] probe weights: {args.probe}", flush=True)


if __name__ == "__main__":
    main()
