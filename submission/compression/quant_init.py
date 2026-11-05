"""Build the QAT init (``qat.init_file``) from the merged model with hessian_gptq.py.

Settings come from the config's ``quant_init`` section:

- ``rotate`` quantizes in a Hadamard-rotated basis (rotation.py), and
  ``input_only`` rotates only the input side.
- ``ecq`` replaces the 2/4-bit layer list. Every layer then gets codes in an
  ``ecq_bits`` range, with one step per row at equal rate-distortion slope,
  sized to ``target_mb`` of codes and steps.
- ``prune_neurons`` removes that many MLP neurons per layer, with OBS
  compensation.
- ``sequential`` collects each layer's Hessian from the already-quantized
  layers before it, and ``act_order`` uses GPTQModel's act_group_aware order.

The init holds, per layer, the restored weight in the quantized basis, the
scales and the bits, plus keep masks for pruned layers and the rotations.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import re
import zlib

from safetensors.torch import save_file
import torch
from torch import nn

from .gptq import repair_triton_autotuners, transcript_calibration_ids
from .hessian_gptq import (
    collect_hessians,
    collect_row_fisher,
    ecq_row_scales,
    gptq_error_weight,
    gptq_quantize,
    hessian_key,
    mlp_neuron_keep,
    prune_compensate,
    quantize_layers,
    sequential_quantize,
)
from .lowbit import pack_codes, pack_planes
from .rotation import Rotations
from .utils import ProjectSettings, get_logger


LOGGER = get_logger("compression.quant_init")


def deflated_bytes(tensors: dict[str, torch.Tensor]) -> int:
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


def init_record(settings: ProjectSettings) -> dict:
    """What the init depends on, saved beside it so a stale init is not reused."""
    return {
        **asdict(settings.quant_init),
        "adapter": settings.finetune.adapter_path,
        "high_bits_file": settings.gptq.high_bits_file,
        "group_size": settings.gptq.group_size,
        "calibration_samples": settings.calibration.samples,
        "calibration_seed": settings.calibration.seed,
    }


def record_path(init_file: Path) -> Path:
    return init_file.with_suffix(".json")


@torch.no_grad()
def _restored(
    weight: torch.Tensor,
    rotations: Rotations | None,
    keep: tuple[torch.Tensor, int] | None,
    shape: tuple[int, ...],
) -> torch.Tensor:
    """A quantized-basis weight in the original basis and shape."""
    if rotations is not None:
        weight = rotations.unrotate_weight(weight)
    if keep is not None:
        indices, dimension = keep
        full = torch.zeros(shape, device=weight.device)
        weight = full.index_copy(dimension, indices.to(weight.device), weight)
    return weight


def build_quant_init(
    model: nn.Module,
    tokenizer,
    settings: ProjectSettings,
    modules: dict[str, nn.Linear],
    *,
    cache: Path | None = None,
) -> tuple[dict[str, torch.Tensor], Rotations | None, dict[str, tuple[torch.Tensor, int]]]:
    """
    Quantize ``modules`` of the merged ``model``; return the init tensors, the
    rotations and the keep masks of pruned layers.

    ``cache`` loads the full-precision Hessians from that file (and the row
    Fisher from ``<stem>_fisher.pt``), or saves them there.
    """
    init = settings.quant_init
    device = next(model.parameters()).device
    model.eval()
    use_cache = model.config.use_cache
    model.config.use_cache = False
    repair_triton_autotuners()

    high = set(json.loads((settings.project_root / settings.gptq.high_bits_file).read_text()))
    layer_bits = {
        name: settings.gptq.high_bits if name in high else settings.gptq.bits
        for name in modules
    }

    calibration = transcript_calibration_ids(settings, tokenizer)
    LOGGER.info("%d calibration samples, %d tokens", len(calibration), sum(map(len, calibration)))

    cached = torch.load(cache, mmap=True) if cache and cache.exists() else {}
    fisher_cache = cache.with_name(cache.stem + "_fisher.pt") if cache else None
    fisher = torch.load(fisher_cache) if fisher_cache and fisher_cache.exists() else None
    if (init.ecq or init.prune_neurons) and fisher is None:
        fisher = collect_row_fisher(
            model,
            modules,
            (
                torch.tensor([ids[: init.fisher_length]], device=device)
                for ids in calibration[: init.fisher_samples]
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
            (torch.tensor([ids], device=device) for ids in calibration),
        )
        if cache:
            torch.save({"hessians": {key: value.cpu() for key, value in hessians.items()}}, cache)
    else:
        hessians = {key: value.to(device) for key, value in hessians.items()}
    if fisher is not None:
        fisher = {key: value.to(device) for key, value in fisher.items()}

    # Original-basis weights to quantize; pruned layers keep only their rows
    # (gate, up) or columns (down) of the kept neurons.
    weights = {name: module.weight.detach() for name, module in modules.items()}
    row_fisher = dict(fisher) if fisher is not None else {}
    keeps: dict[str, tuple[torch.Tensor, int]] = {}

    if init.prune_neurons:
        for name in modules:
            if not name.endswith("mlp.down_proj"):
                continue
            prefix = name[: -len("down_proj")]
            down_hessian = hessians[hessian_key(name)]
            keep = mlp_neuron_keep(
                weights[name],
                down_hessian,
                fisher[name],
                weights[name].shape[1] - init.prune_neurons,
            )
            weights[name] = prune_compensate(weights[name], down_hessian, keep).to(torch.bfloat16)
            keeps[name] = (keep, 1)
            for leaf in ("gate_proj", "up_proj"):
                weights[prefix + leaf] = weights[prefix + leaf][keep]
                row_fisher[prefix + leaf] = fisher[prefix + leaf][keep]
                keeps[prefix + leaf] = (keep, 0)
        LOGGER.info("Pruned %d neurons in %d MLPs", init.prune_neurons, len(keeps) // 3)

    def hessian_for(name: str) -> torch.Tensor:
        hessian = hessians[hessian_key(name)]
        if name in keeps and keeps[name][1] == 1:
            keep = keeps[name][0]
            hessian = hessian[keep][:, keep]
        return hessian

    rotations = Rotations(input_only=init.input_only).to(device) if init.rotate else None
    row_scales = None

    if init.ecq:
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
            bits=init.ecq_bits,
            target_bytes=init.target_mb * 1e6,
        )
        del rotated
        layer_bits = {name: init.ecq_bits for name in modules}
        LOGGER.info("ECQ t %.4g", t)

    if init.sequential:
        tensors: dict[str, torch.Tensor] = {}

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
                scale_factor=init.scale_factor,
                row_scales=None if steps is None else steps.to(weight.device),
                act_order=init.act_order,
            )
            dequantized = codes.float() * scales.repeat_interleave(codes.shape[1] // scales.shape[1], dim=1)
            tensors[f"{name}.weight"] = dequantized.cpu()
            tensors[f"{name}.scales"] = scales.cpu()
            tensors[f"{name}.bits"] = torch.tensor([layer_bits[name]], dtype=torch.int64)
            restored = _restored(dequantized, rotations, keeps.get(name), tuple(module.weight.shape))
            return restored.to(module.weight.dtype)

        del hessians
        torch.cuda.empty_cache()
        # sequential_quantize copies restored weights into the model; QAT's
        # teacher is a copy of it, so the full-precision weights go back after.
        originals = {name: module.weight.detach().cpu() for name, module in modules.items()}
        sequential_quantize(
            model,
            model.get_submodule("model.layers"),
            modules,
            [torch.tensor([ids], device=device) for ids in calibration],
            quantize,
        )
        for name, module in modules.items():
            module.weight.data.copy_(originals.pop(name))
    else:
        tensors = quantize_layers(
            weights,
            hessian_for,
            layer_bits,
            group_size=settings.gptq.group_size,
            scale_factor=init.scale_factor,
            rotations=rotations,
            row_scales=row_scales,
            act_order=init.act_order,
        )
        del hessians

    if rotations is not None:
        tensors.update({key: value.cpu() for key, value in rotations.state_dict().items()})
    for name, (keep, dimension) in keeps.items():
        tensors[f"{name}.keep"] = keep.to(torch.int32).cpu()
        tensors[f"{name}.keep_dim"] = torch.tensor([dimension], dtype=torch.int64)

    model.config.use_cache = use_cache
    torch.cuda.empty_cache()
    return tensors, rotations, keeps


def save_quant_init(tensors: dict[str, torch.Tensor], settings: ProjectSettings, init_file: Path) -> None:
    """Write the init and its record."""
    init_file.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, init_file)
    record_path(init_file).write_text(json.dumps(init_record(settings), indent=2), encoding="utf-8")
    LOGGER.info(
        "QAT init: %d layers, codes+scales %.1f MB: %s",
        sum(key.endswith(".scales") for key in tensors),
        deflated_bytes(tensors) / 1e6,
        init_file,
    )


def dense_probe_weights(
    tensors: dict[str, torch.Tensor],
    rotations: Rotations | None,
    keeps: dict[str, tuple[torch.Tensor, int]],
    modules: dict[str, nn.Linear],
) -> dict[str, torch.Tensor]:
    """The dense weights the init restores to, for evaluation/kl_probe.py."""
    device = next(iter(modules.values())).weight.device
    return {
        f"{name}.weight": _restored(
            tensors[f"{name}.weight"].to(device),
            rotations,
            keeps.get(name),
            tuple(module.weight.shape),
        ).to(torch.bfloat16).cpu()
        for name, module in modules.items()
    }


def layer_filter(modules: dict[str, nn.Linear], pattern: str) -> dict[str, nn.Linear]:
    """Modules whose names match ``pattern``, for smoke tests."""
    return {name: module for name, module in modules.items() if re.search(pattern, name)} if pattern else modules
