#!/usr/bin/env python3
"""Build a QAT init outside the recipe, with submission/compression/quant_init.py.

Settings come from the config's ``quant_init`` section; the flags override
them, for ablations. ``--probe`` also writes the dense weights the init
restores to, for evaluation/kl_probe.py, and ``--cache`` reuses Hessians and
Fisher between builds.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from safetensors.torch import save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from submission.compression.quant_init import (
    build_quant_init,
    deflated_bytes,
    dense_probe_weights,
    layer_filter,
    save_quant_init,
)
from submission.compression.recipe import CompressionRecipe
from submission.recovery.qat import quantized_modules
from submission.recovery.transfer_learning import merge_adapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rotate", action="store_true", default=None)
    parser.add_argument("--input-only", action="store_true", default=None, help="Rotate only the input side")
    parser.add_argument("--ecq", action="store_true", default=None)
    parser.add_argument("--ecq-bits", type=int)
    parser.add_argument("--target-mb", type=float, help="ECQ codes and steps")
    parser.add_argument("--fisher-samples", type=int)
    parser.add_argument("--fisher-length", type=int)
    parser.add_argument("--prune-neurons", type=int, help="MLP neurons to remove per layer")
    parser.add_argument("--scale-factor", type=float)
    parser.add_argument("--act-order", action="store_true", default=None, help="GPTQModel's act_group_aware order")
    parser.add_argument("--sequential", action="store_true", default=None, help="Layer by layer, from quantized inputs")
    parser.add_argument("--samples", type=int, help="Calibration samples, default from config")
    parser.add_argument("--probe", type=Path, help="Also write dense restored weights here")
    parser.add_argument("--layer-filter", default="", help="Regex on layer names, for smoke tests")
    parser.add_argument("--cache", type=Path, help="Load Hessians and Fisher from here, or save them")
    args = parser.parse_args()

    settings = CompressionRecipe.from_default_config(args.config).settings
    overrides = {
        field: getattr(args, field)
        for field in settings.quant_init.__dataclass_fields__
        if getattr(args, field, None) is not None
    }
    settings = replace(settings, quant_init=replace(settings.quant_init, **overrides))
    if args.samples:
        settings = replace(settings, calibration=replace(settings.calibration, samples=args.samples))

    base = settings.model.base_model
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model = merge_adapter(model, Path(settings.finetune.adapter_path)).eval()
    modules = layer_filter(quantized_modules(model), args.layer_filter)

    tensors, rotations, keeps = build_quant_init(model, tokenizer, settings, modules, cache=args.cache)
    save_quant_init(tensors, settings, args.output)
    init = settings.quant_init
    print(
        f"[init] {len(modules)} layers, rotate {init.rotate}, input only {init.input_only}, "
        f"ecq {init.ecq}, pruned {init.prune_neurons}, act order {init.act_order}, "
        f"sequential {init.sequential}, scale factor {init.scale_factor}, "
        f"codes+scales {deflated_bytes(tensors) / 1e6:.1f} MB: {args.output}",
        flush=True,
    )
    if args.probe:
        save_file(dense_probe_weights(tensors, rotations, keeps, modules), args.probe)
        print(f"[init] probe weights: {args.probe}", flush=True)


if __name__ == "__main__":
    main()
