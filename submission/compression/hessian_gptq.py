"""GPTQ on Hessians collected from the full-precision model, for the 10% tier.

Unlike ``gptq.py`` (GPTQModel, layer by layer), all Hessians come from one pass
of the unquantized model, so a layer can be quantized in any basis: with
``rotations``, GPTQ runs on ``R_out @ W @ R_in.T`` against ``R_in @ H @ R_in.T``.
Groups are contiguous columns, as QAT assumes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import nn

from .lowbit import MIN_SCALE, code_range
from .rotation import Rotations
from .utils import get_logger


LOGGER = get_logger("compression.hessian_gptq")

DAMPING = 0.01
BLOCK_SIZE = 128

# Layers that read the same input share one Hessian.
_SHARED_INPUT = {
    "in_proj_z": "in_proj_qkv",
    "k_proj": "q_proj",
    "v_proj": "q_proj",
    "up_proj": "gate_proj",
}


def hessian_key(name: str) -> str:
    prefix, _, leaf = name.rpartition(".")
    return f"{prefix}.{_SHARED_INPUT.get(leaf, leaf)}"


@torch.no_grad()
def collect_hessians(
    model: nn.Module,
    modules: dict[str, nn.Linear],
    batches: Iterable,
    call: Callable | None = None,
) -> dict[str, torch.Tensor]:
    """
    Mean ``x x^T`` of each layer's input over all calibration tokens.

    ``call(batch)`` runs one batch; by default ``batch`` is input ids for ``model``.
    """
    hessians: dict[str, torch.Tensor] = {}
    tokens: dict[str, int] = {}
    hooks = []

    for name, module in modules.items():
        key = hessian_key(name)
        if key != name and key in modules:
            continue

        def hook(_module, inputs, key=key):
            x = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
            if key not in hessians:
                hessians[key] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                tokens[key] = 0
            hessians[key].addmm_(x.T, x)
            tokens[key] += x.shape[0]

        hooks.append(module.register_forward_pre_hook(hook))

    try:
        for index, batch in enumerate(batches):
            if call is None:
                model(input_ids=batch, logits_to_keep=1)
                if (index + 1) % 64 == 0:
                    LOGGER.info("Hessians: %d calibration samples", index + 1)
            else:
                call(batch)
    finally:
        for hook in hooks:
            hook.remove()

    return {key: hessian / tokens[key] for key, hessian in hessians.items()}


def group_scales(
    weight: torch.Tensor,
    bits: int,
    scale_factor: float,
) -> torch.Tensor:
    """Symmetric scale of each row over the columns given, as ``initial_scales``."""
    largest = weight.abs().amax(dim=1)
    return (
        (2 * largest / ((1 << bits) - 1) * scale_factor)
        .clamp_min(MIN_SCALE)
        .to(torch.float16)
        .to(torch.float32)
    )


@torch.no_grad()
def gptq_quantize(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    scale_factor: float = 1.0,
    row_scales: torch.Tensor | None = None,
    act_order: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Signed int8 codes and float32 scales per (row, group) for ``weight``.

    ``act_order`` quantizes groups in order of falling Hessian mass and, inside
    each group, columns by falling Hessian diagonal (GPTQModel's
    act_group_aware), so groups stay contiguous in the stored layout.

    Standard GPTQ: columns in order, error spread over later columns through
    the Cholesky factor of the inverse Hessian. ``row_scales`` fixes one step
    per row (``group_size`` is then the column count) instead of each group's
    largest weight setting it.
    """
    weight = weight.float().clone()
    hessian = hessian.float().clone()
    rows, columns = weight.shape
    low, high = code_range(bits)

    if row_scales is not None:
        group_size = columns
    elif columns % group_size or (group_size % BLOCK_SIZE and BLOCK_SIZE % group_size):
        raise ValueError(f"{columns} columns do not split into groups of {group_size}")

    if act_order:
        diagonal = hessian.diagonal().reshape(-1, group_size)
        group_order = diagonal.sum(dim=1).argsort(descending=True)
        inside = diagonal.argsort(dim=1, descending=True)
        order = (group_order[:, None] * group_size + inside[group_order]).reshape(-1)
        codes, scales = gptq_quantize(
            weight[:, order],
            hessian[order][:, order],
            bits=bits,
            group_size=group_size,
            scale_factor=scale_factor,
            row_scales=row_scales,
        )
        inverse_order = order.argsort()
        group_inverse = group_order.argsort()
        return codes[:, inverse_order], scales[:, group_inverse]

    dead = hessian.diagonal() == 0
    hessian[dead, dead] = 1
    weight[:, dead] = 0

    hessian.diagonal().add_(DAMPING * hessian.diagonal().mean())
    inverse = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)),
        upper=True,
    )

    codes = torch.zeros(rows, columns, dtype=torch.int8, device=weight.device)
    scales = torch.zeros(rows, columns // group_size, device=weight.device)

    for start in range(0, columns, BLOCK_SIZE):
        end = min(start + BLOCK_SIZE, columns)
        block = weight[:, start:end].clone()
        errors = torch.zeros_like(block)
        block_inverse = inverse[start:end, start:end]

        for offset in range(end - start):
            column = start + offset

            if column % group_size == 0:
                # The group's remaining columns, with errors spread so far.
                group = torch.cat(
                    [block[:, offset:], weight[:, end:column + group_size]],
                    dim=1,
                )[:, :group_size]
                scale = (
                    row_scales.float()
                    if row_scales is not None
                    else group_scales(group, bits, scale_factor)
                )
                scales[:, column // group_size] = scale

            w = block[:, offset]
            code = (w / scale).round().clamp(low, high)
            codes[:, column] = code.to(torch.int8)
            error = (w - code * scale) / block_inverse[offset, offset]
            block[:, offset:] -= error[:, None] * block_inverse[offset, offset:][None, :]
            errors[:, offset] = error

        weight[:, end:] -= errors @ inverse[start:end, end:]

    return codes, scales


def quantize_layers(
    weights: dict[str, torch.Tensor],
    hessian_for: Callable[[str], torch.Tensor],
    layer_bits: dict[str, int],
    *,
    group_size: int,
    scale_factor: float = 1.0,
    rotations: Rotations | None = None,
    row_scales: dict[str, torch.Tensor] | None = None,
    act_order: bool = False,
) -> dict[str, torch.Tensor]:
    """
    QAT init tensors: ``.weight`` (dequantized, in the quantized basis),
    ``.scales`` and ``.bits``. ``weights`` are in the original basis (a pruned
    layer's already reduced) and ``hessian_for`` gives each one's input
    Hessian to match. ``row_scales`` gives a layer one step per row, so its
    scales have a single column.
    """
    tensors: dict[str, torch.Tensor] = {}

    for index, (name, weight) in enumerate(weights.items()):
        hessian = hessian_for(name)
        weight = weight.to(hessian.device).float()

        if rotations is not None:
            weight = rotations.rotate_weight(weight)
            hessian = rotations.rotate_hessian(hessian)

        steps = row_scales.get(name) if row_scales is not None else None
        codes, scales = gptq_quantize(
            weight,
            hessian,
            bits=layer_bits[name],
            group_size=group_size,
            scale_factor=scale_factor,
            row_scales=None if steps is None else steps.to(weight.device),
            act_order=act_order,
        )
        dequantized = codes.float() * scales.repeat_interleave(
            codes.shape[1] // scales.shape[1],
            dim=1,
        )
        tensors[f"{name}.weight"] = dequantized.cpu()
        tensors[f"{name}.scales"] = scales.cpu()
        tensors[f"{name}.bits"] = torch.tensor([layer_bits[name]], dtype=torch.int64)

        if (index + 1) % 20 == 0:
            LOGGER.info("GPTQ: %d of %d layers", index + 1, len(weights))

    if rotations is not None:
        tensors.update(rotations.state_dict())

    return tensors


def entropy_bytes(codes: torch.Tensor, bits: int) -> float:
    """
    Bytes for ``codes`` at their per-code entropy, which the planes layout
    (``lowbit.pack_planes``) about matches at low entropy.
    """
    low, _ = code_range(bits)
    counts = torch.bincount(codes.reshape(-1).long() - low, minlength=1 << bits).float()
    probabilities = counts[counts > 0] / codes.numel()
    return float(-(probabilities * probabilities.log2()).sum()) * codes.numel() / 8


def ecq_row_scales(
    weights: dict[str, torch.Tensor],
    fisher: dict[str, torch.Tensor],
    error_weights: dict[str, float],
    *,
    bits: int,
    target_bytes: float,
    iterations: int = 30,
) -> tuple[dict[str, torch.Tensor], float]:
    """
    One step per row, at equal rate-distortion slope across all rows.

    With uniform steps ``s`` and entropy-coded codes, a row's error is about
    ``F_r h s^2 / 12`` and its rate falls by ``columns`` bits per halving of
    ``s``, so equal slope means ``s_r = t sqrt(columns / (F_r h))``. ``t``
    is bisected until rounded codes fill ``target_bytes`` (entropy estimate;
    float16 steps add ``2`` bytes per row).
    """
    low, high = code_range(bits)
    shapes = {name: (weight.shape[0], weight.shape[1]) for name, weight in weights.items()}
    base = {
        name: (shapes[name][1] / (fisher[name].clamp_min(1e-30) * error_weights[name])).sqrt()
        for name in weights
    }

    def scales_for(t: float) -> dict[str, torch.Tensor]:
        return {
            name: (t * value).clamp_min(MIN_SCALE).to(torch.float16).to(torch.float32)
            for name, value in base.items()
        }

    def size(t: float) -> float:
        total = 0.0
        for name, scale in scales_for(t).items():
            weight = weights[name]
            codes = (weight / scale.to(weight.device)[:, None]).round().clamp(low, high).to(torch.int8)
            total += entropy_bytes(codes, bits) + 2 * shapes[name][0]
        return total

    # Larger t, coarser steps, fewer bytes.
    lower, upper = 1e-12, 1e2
    for _ in range(iterations):
        middle = (lower * upper) ** 0.5
        if size(middle) > target_bytes:
            lower = middle
        else:
            upper = middle

    LOGGER.info("ECQ: t %.4g, estimated %.1f MB", upper, size(upper) / 1e6)
    return scales_for(upper), upper


def mlp_neuron_keep(
    down_weight: torch.Tensor,
    down_hessian: torch.Tensor,
    down_fisher: torch.Tensor | None,
    keep_count: int,
) -> torch.Tensor:
    """
    Sorted indices of the ``keep_count`` MLP neurons whose removal costs most.

    Removing neuron ``j`` drops ``W_down[:, j] a_j``; its KL cost is about
    ``E[a_j^2] sum_r F_r W_down[r, j]^2``.
    """
    weight = down_weight.float().square()
    if down_fisher is not None:
        weight = weight * down_fisher.float()[:, None]
    scores = down_hessian.diagonal().float() * weight.sum(dim=0)
    return scores.topk(keep_count).indices.sort().values


def prune_compensate(
    down_weight: torch.Tensor,
    down_hessian: torch.Tensor,
    keep: torch.Tensor,
) -> torch.Tensor:
    """
    The kept columns of ``W_down``, updated to absorb the pruned ones' output:
    ``W_k + W_p H_pk H_kk^-1``, the least-squares fit of ``W x`` on the kept inputs.
    """
    weight = down_weight.float()
    hessian = down_hessian.float()
    pruned = torch.ones(weight.shape[1], dtype=torch.bool, device=weight.device)
    pruned[keep] = False
    kept_hessian = hessian[keep][:, keep].clone()
    kept_hessian.diagonal().add_(DAMPING * kept_hessian.diagonal().mean())
    cross = hessian[pruned][:, keep]
    correction = torch.cholesky_solve(
        (weight[:, pruned] @ cross).T,
        torch.linalg.cholesky(kept_hessian),
    ).T
    return weight[:, keep] + correction


def collect_row_fisher(
    model: nn.Module,
    modules: dict[str, nn.Linear],
    batches: Iterable[torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Mean squared loss gradient of each layer's outputs, per output row.

    The loss is the model's own next-token loss on its own transcripts, so
    ``E[g^2]`` approximates the Fisher, the curvature of KL to the original.
    A weight error ``e`` in row ``r`` then costs about ``F_r e^T H e / 2``.
    """
    fisher: dict[str, torch.Tensor] = {}
    tokens = 0
    hooks = []

    def forward_hook(_module, _inputs, output, name):
        def gradient_hook(gradient):
            squares = gradient.reshape(-1, gradient.shape[-1]).float().square().sum(0)
            fisher[name] = fisher[name] + squares if name in fisher else squares

        output.register_hook(gradient_hook)

    for name, module in modules.items():
        hooks.append(
            module.register_forward_hook(
                lambda module, inputs, output, name=name: forward_hook(module, inputs, output, name)
            )
        )

    # Weights stay frozen; the embedding output carries the graph.
    hooks.append(
        model.get_input_embeddings().register_forward_hook(
            lambda _module, _inputs, output: output.requires_grad_()
        )
    )

    try:
        for index, input_ids in enumerate(batches):
            logits = model(input_ids=input_ids).logits[0, :-1].float()
            loss = nn.functional.cross_entropy(logits, input_ids[0, 1:], reduction="sum")
            loss.backward()
            tokens += input_ids.shape[1]
            del logits, loss
            if (index + 1) % 16 == 0:
                LOGGER.info("Fisher: %d calibration samples", index + 1)
    finally:
        for hook in hooks:
            hook.remove()

    return {name: value / tokens for name, value in fisher.items()}


def gptq_error_weight(hessian: torch.Tensor) -> float:
    """
    ``sum_c 1 / U_cc^2`` for the upper Cholesky factor ``U`` of the damped
    inverse Hessian: GPTQ's output error per unit of squared rounding error.
    """
    hessian = hessian.float().clone()
    dead = hessian.diagonal() == 0
    hessian[dead, dead] = 1
    hessian.diagonal().add_(DAMPING * hessian.diagonal().mean())
    upper = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)),
        upper=True,
    )
    return float(upper.diagonal().square().reciprocal().sum())


# GPTQModel's true-sequential order inside a decoder layer: each group's
# Hessians come from inputs the earlier groups already quantized.
SEQUENTIAL_GROUPS = (
    ("in_proj_qkv", "in_proj_z", "q_proj", "k_proj", "v_proj"),
    ("out_proj", "o_proj"),
    ("gate_proj", "up_proj"),
    ("down_proj",),
)


class _Captured(Exception):
    pass


@torch.no_grad()
def sequential_quantize(
    model: nn.Module,
    layers: nn.ModuleList,
    modules: dict[str, nn.Linear],
    batches: list[torch.Tensor],
    quantize: Callable[[str, torch.Tensor], torch.Tensor],
) -> None:
    """
    Quantize decoder layers in order, each from inputs the earlier ones changed.

    Layer 0's inputs and each layer type's keyword arguments are captured once
    per sample; then every layer runs alone. Within a layer the groups of
    :data:`SEQUENTIAL_GROUPS` go in order: Hessians are collected for a group,
    ``quantize(name, hessian)`` returns each module's restored dense weight,
    which replaces it, and the next group sees the change. The layer's outputs
    become the next layer's inputs.
    """
    states: list[torch.Tensor] = []
    arguments: list[dict[str, dict]] = []
    types = [getattr(layer, "layer_type", None) or getattr(layer, "block_type", "") for layer in layers]
    first_of_type = {kind: types.index(kind) for kind in set(types)}

    for input_ids in batches:
        captured: dict[str, dict] = {}

        def capture(index):
            def hook(_layer, args, kwargs):
                if index == 0:
                    states.append(args[0] if args else kwargs["hidden_states"])
                captured[types[index]] = {key: value for key, value in kwargs.items() if key != "hidden_states"}
                if len(captured) == len(first_of_type):
                    raise _Captured
            return hook

        hooks = [
            layers[index].register_forward_pre_hook(capture(index), with_kwargs=True)
            for index in sorted(first_of_type.values())
        ]
        try:
            model(input_ids=input_ids, logits_to_keep=1)
        except _Captured:
            pass
        finally:
            for hook in hooks:
                hook.remove()
        arguments.append(captured)

    names_by_layer = {
        index: [name for name in modules if f".layers.{index}." in name]
        for index in range(len(layers))
    }

    for index, layer in enumerate(layers):
        for group in SEQUENTIAL_GROUPS:
            names = [name for name in names_by_layer[index] if name.rsplit(".", 1)[-1] in group]
            if not names:
                continue
            hessians = collect_hessians(
                layer,
                {name: modules[name] for name in names},
                (
                    (state, arguments[sample][types[index]])
                    for sample, state in enumerate(states)
                ),
                call=lambda inputs: layer(inputs[0], **inputs[1]),
            )
            for name in names:
                modules[name].weight.copy_(quantize(name, hessians[hessian_key(name)]))
            del hessians

        for sample, state in enumerate(states):
            output = layer(state, **arguments[sample][types[index]])
            states[sample] = output[0] if isinstance(output, tuple) else output

        LOGGER.info("Sequential GPTQ: layer %d of %d", index + 1, len(layers))
