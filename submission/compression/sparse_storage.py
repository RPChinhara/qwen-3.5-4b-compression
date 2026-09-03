"""2:4-aware GPTQ checkpoint storage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


FORMAT = "cs6013_sparse_2_4_gptq_v1"
BITS = 4
PACK_BITS = 32
PACK_FACTOR = PACK_BITS // BITS


# Six possible ways of selecting two positions from four.
_PATTERN_TABLE = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)

_PATTERN_TO_CODE = {
    pattern: code
    for code, pattern in enumerate(_PATTERN_TABLE)
}


def _pack_3bit(values: torch.Tensor) -> torch.Tensor:
    """Pack values in [0, 7] into a dense 3-bit byte stream."""
    import numpy as np

    values = (
        values.detach()
        .cpu()
        .to(torch.uint8)
        .flatten()
        .numpy()
    )

    if values.size == 0:
        return torch.empty(0, dtype=torch.uint8)

    if np.any(values > 7):
        raise ValueError("3-bit values must be in [0, 7].")

    n = values.size
    n_bytes = (n * 3 + 7) // 8

    # Pad to 8 values = 24 bits = 3 bytes.
    padded_n = ((n + 7) // 8) * 8

    if padded_n != n:
        values = np.pad(
            values,
            (0, padded_n - n),
            constant_values=0,
        )

    groups = values.reshape(-1, 8).astype(np.uint32)

    x = (
        groups[:, 0]
        | (groups[:, 1] << 3)
        | (groups[:, 2] << 6)
        | (groups[:, 3] << 9)
        | (groups[:, 4] << 12)
        | (groups[:, 5] << 15)
        | (groups[:, 6] << 18)
        | (groups[:, 7] << 21)
    )

    packed = np.empty(
        (groups.shape[0], 3),
        dtype=np.uint8,
    )

    packed[:, 0] = x & 0xFF
    packed[:, 1] = (x >> 8) & 0xFF
    packed[:, 2] = (x >> 16) & 0xFF

    return torch.from_numpy(
        packed.reshape(-1)[:n_bytes].copy()
    )


def _unpack_3bit(
    packed: torch.Tensor,
    count: int,
) -> torch.Tensor:
    """Unpack a dense 3-bit byte stream into values in [0, 7]."""
    import numpy as np

    packed = (
        packed.detach()
        .cpu()
        .to(torch.uint8)
        .flatten()
        .numpy()
    )

    if count == 0:
        return torch.empty(0, dtype=torch.uint8)

    n_groups = (count + 7) // 8

    padded = np.zeros(
        n_groups * 3,
        dtype=np.uint8,
    )
    padded[: packed.size] = packed

    b = padded.reshape(-1, 3).astype(np.uint32)

    x = (
        b[:, 0]
        | (b[:, 1] << 8)
        | (b[:, 2] << 16)
    )

    values = np.empty(
        (n_groups, 8),
        dtype=np.uint8,
    )

    values[:, 0] = x & 0x7
    values[:, 1] = (x >> 3) & 0x7
    values[:, 2] = (x >> 6) & 0x7
    values[:, 3] = (x >> 9) & 0x7
    values[:, 4] = (x >> 12) & 0x7
    values[:, 5] = (x >> 15) & 0x7
    values[:, 6] = (x >> 18) & 0x7
    values[:, 7] = (x >> 21) & 0x7

    return torch.from_numpy(
        values.reshape(-1)[:count].copy()
    )


def _pack_4bit(values: torch.Tensor) -> torch.Tensor:
    """Pack two 4-bit values into one byte."""

    values = values.to(torch.uint8).flatten().cpu()

    n = values.numel()

    out = torch.zeros(
        (n + 1) // 2,
        dtype=torch.uint8,
    )

    out[: n // 2] = (
        values[0 : 2 * (n // 2) : 2]
        | (values[1 : 2 * (n // 2) : 2] << 4)
    )

    if n % 2:
        out[-1] = values[-1]

    return out


def _unpack_4bit(
    packed: torch.Tensor,
    count: int,
) -> torch.Tensor:
    """Unpack packed 4-bit values."""

    packed = packed.to(torch.uint8).flatten().cpu()

    out = torch.empty(
        count,
        dtype=torch.uint8,
    )

    n_pairs = count // 2

    if n_pairs:
        out[0 : 2 * n_pairs : 2] = packed[:n_pairs] & 0x0F
        out[1 : 2 * n_pairs : 2] = packed[:n_pairs] >> 4

    if count % 2:
        out[-1] = packed[-1] & 0x0F

    return out


def _unpack_gptq_qweight(
    qweight: torch.Tensor,
    in_features: int,
    out_features: int,
) -> torch.Tensor:
    """Convert GPTQ packed qweight to logical [out, in] uint8 codes."""

    qweight = qweight.detach().cpu()

    if qweight.dtype != torch.int32:
        qweight = qweight.to(torch.int32)

    packed_rows = qweight.shape[0]

    shifts = torch.arange(
        0,
        PACK_BITS,
        BITS,
        dtype=torch.int64,
    )

    words = qweight.to(torch.int64).unsqueeze(-1)

    codes = (
        torch.bitwise_right_shift(
            words,
            shifts,
        )
        & 0xF
    )

    # [packed_input, output, 8]
    codes = codes.reshape(
        packed_rows,
        out_features,
        PACK_FACTOR,
    )

    # [input, output]
    codes = codes.permute(
        0,
        2,
        1,
    ).reshape(
        packed_rows * PACK_FACTOR,
        out_features,
    )

    codes = codes[:in_features]

    # GPTQ logical weight convention is [out, in].
    return codes.T.contiguous().to(torch.uint8)


def _unpack_gptq_qzeros(
    qzeros: torch.Tensor,
    groups: int,
    out_features: int,
) -> torch.Tensor:
    """Convert GPTQ packed qzeros to [groups, out] uint8."""

    qzeros = qzeros.detach().cpu()

    if qzeros.dtype != torch.int32:
        qzeros = qzeros.to(torch.int32)

    packed = qzeros.reshape(
        groups,
        -1,
    )

    words = packed.to(torch.int64).unsqueeze(-1)

    shifts = torch.arange(
        0,
        PACK_BITS,
        BITS,
        dtype=torch.int64,
    )

    zeros = (
        torch.bitwise_right_shift(
            words,
            shifts,
        )
        & 0xF
    )

    zeros = zeros.reshape(
        groups,
        -1,
    )

    return zeros[:, :out_features].to(torch.uint8).contiguous()


def _mask_to_pattern(
    mask: torch.Tensor,
) -> torch.Tensor:
    """Convert a [out, in] 2:4 keep mask into 3-bit pattern codes."""

    mask = mask.detach().cpu().bool()

    out_features, in_features = mask.shape

    if in_features % 4 != 0:
        raise ValueError(
            f"2:4 storage requires in_features divisible by 4; "
            f"got {in_features}"
        )

    grouped = mask.reshape(
        out_features,
        in_features // 4,
        4,
    )

    counts = grouped.sum(dim=-1)

    if not torch.all(counts == 2):
        bad = torch.nonzero(
            counts != 2,
            as_tuple=False,
        )[0]

        raise ValueError(
            "Sparse mask is not a valid 2:4 mask: "
            f"group {tuple(bad.tolist())} contains "
            f"{int(counts[tuple(bad.tolist())])} "
            "kept weights instead of 2."
        )

    patterns = torch.empty(
        out_features,
        in_features // 4,
        dtype=torch.uint8,
    )

    for code, positions in enumerate(_PATTERN_TABLE):
        candidate = torch.zeros_like(grouped)

        candidate[..., positions[0]] = True
        candidate[..., positions[1]] = True

        matches = torch.all(
            grouped == candidate,
            dim=-1,
        )

        patterns[matches] = code

    return patterns


def _pattern_positions(
    patterns: torch.Tensor,
) -> torch.Tensor:
    """Return [groups, 2] position indices for pattern codes."""

    result = torch.empty(
        patterns.numel(),
        2,
        dtype=torch.long,
    )

    flat = patterns.flatten()

    for code, positions in enumerate(_PATTERN_TABLE):
        selected = flat == code
        result[selected, 0] = positions[0]
        result[selected, 1] = positions[1]

    return result


def _extract_sparse_gptq(
    module: TorchLinear,
    mask: torch.Tensor,
) -> dict[str, Any]:
    """Extract GPTQ data while retaining only 2:4 survivor codes."""

    in_features = int(module.in_features)
    out_features = int(module.out_features)

    if in_features % 4 != 0:
        raise ValueError(
            f"{module}: input dimension {in_features} is not divisible by 4"
        )

    if mask.shape != (out_features, in_features):
        raise ValueError(
            f"Mask shape {tuple(mask.shape)} does not match "
            f"GPTQ layer {(out_features, in_features)}"
        )

    pattern = _mask_to_pattern(mask)

    qcodes = _unpack_gptq_qweight(
        module.qweight,
        in_features,
        out_features,
    )

    grouped_codes = qcodes.reshape(
        out_features,
        in_features // 4,
        4,
    )

    positions = _pattern_positions(pattern)

    rows = torch.arange(
        out_features,
        dtype=torch.long,
    ).unsqueeze(1)

    groups = torch.arange(
        in_features // 4,
        dtype=torch.long,
    ).unsqueeze(0)

    pos0 = positions[:, 0].reshape(
        out_features,
        in_features // 4,
    )

    pos1 = positions[:, 1].reshape(
        out_features,
        in_features // 4,
    )

    values0 = grouped_codes[
        rows,
        groups,
        pos0,
    ]

    values1 = grouped_codes[
        rows,
        groups,
        pos1,
    ]

    qvalues = torch.stack(
        (values0, values1),
        dim=-1,
    ).to(torch.uint8)

    groups_count = int(module.scales.shape[0])

    qzeros = _unpack_gptq_qzeros(
        module.qzeros,
        groups_count,
        out_features,
    )

    scales = module.scales.detach().cpu().to(torch.float16)

    if hasattr(module, "g_idx") and module.g_idx is not None:
        g_idx = module.g_idx.detach().cpu().to(torch.int32)
    else:
        group_size = int(
            in_features // groups_count
        )

        g_idx = (
            torch.arange(
                in_features,
                dtype=torch.int32,
            )
            // group_size
        )

    bias = None

    if module.bias is not None:
        bias = module.bias.detach().cpu().to(torch.bfloat16)

    return {
        "kind": "2:4_gptq",
        "shape": (out_features, in_features),
        "bits": BITS,
        "group_size": int(
            in_features // groups_count
        ),
        "qvalues": _pack_4bit(qvalues),
        "qvalue_count": int(qvalues.numel()),
        "qvalue_shape": tuple(qvalues.shape),
        "patterns": _pack_3bit(pattern),
        "pattern_count": int(pattern.numel()),
        "pattern_shape": tuple(pattern.shape),
        "scales": scales,
        "qzeros": _pack_4bit(qzeros),
        "qzero_count": int(qzeros.numel()),
        "qzero_shape": tuple(qzeros.shape),
        "g_idx": g_idx,
        "bias": bias,
    }


def _decode_sparse_gptq(
    entry: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Decode a sparse GPTQ entry to dense BF16 [out, in]."""

    out_features, in_features = entry["shape"]

    qvalue_shape = tuple(entry["qvalue_shape"])
    qvalue_count = int(entry["qvalue_count"])

    qvalues = _unpack_4bit(
        entry["qvalues"],
        qvalue_count,
    ).reshape(qvalue_shape)

    pattern_shape = tuple(entry["pattern_shape"])
    pattern_count = int(entry["pattern_count"])

    patterns = _unpack_3bit(
        entry["patterns"],
        pattern_count,
    ).reshape(pattern_shape)

    qzero_shape = tuple(entry["qzero_shape"])
    qzero_count = int(entry["qzero_count"])

    qzeros = _unpack_4bit(
        entry["qzeros"],
        qzero_count,
    ).reshape(qzero_shape)

    scales = entry["scales"].to(torch.float32)
    g_idx = entry["g_idx"].to(torch.long)

    groups = in_features // 4

    positions = _pattern_positions(
        patterns
    ).reshape(
        out_features,
        groups,
        2,
    )

    # Output is initialized to exact zero. Pruned positions remain zero.
    weight = torch.zeros(
        out_features,
        in_features,
        dtype=torch.float32,
    )

    rows = torch.arange(
        out_features,
        dtype=torch.long,
    ).unsqueeze(1)

    group_ids = torch.arange(
        groups,
        dtype=torch.long,
    ).unsqueeze(0)

    p0 = positions[..., 0]
    p1 = positions[..., 1]

    # Map each surviving input position to its GPTQ group.
    input_ids_0 = group_ids * 4 + p0
    input_ids_1 = group_ids * 4 + p1

    g0 = g_idx[input_ids_0]
    g1 = g_idx[input_ids_1]

    # GPTQ dequantization for surviving values only.
    decoded0 = (
        scales[g0, rows]
        * (
            qvalues[..., 0].to(torch.float32)
            - qzeros[g0, rows].to(torch.float32)
        )
    )

    decoded1 = (
        scales[g1, rows]
        * (
            qvalues[..., 1].to(torch.float32)
            - qzeros[g1, rows].to(torch.float32)
        )
    )

    grouped = weight.reshape(
        out_features,
        groups,
        4,
    )

    grouped[
        rows,
        group_ids,
        p0,
    ] = decoded0

    grouped[
        rows,
        group_ids,
        p1,
    ] = decoded1

    return weight.to(torch.bfloat16), entry.get("bias")

def save_sparse_gptq_checkpoint(
    *,
    model: torch.nn.Module,
    sparse_masks: dict[str, torch.Tensor],
    output_path: str | Path,
    model_name: str,
    metadata: dict[str, Any],
) -> int:
    """Save a 2:4-aware GPTQ checkpoint."""

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    modules = dict(model.named_modules())

    state: dict[str, Any] = {}

    sparse_count = 0

    for name, module in modules.items():

        if not isinstance(module, TorchLinear):
            continue

        mask = sparse_masks.get(
            f"{name}.weight"
        )

        if mask is None:
            mask = sparse_masks.get(name)

        if mask is None:
            continue

        state[name] = _extract_sparse_gptq(
            module,
            mask,
        )

        sparse_count += 1

    # Save all non-GPTQ state.
    quantized_names = set(state)

    dense_state = {}

    for name, tensor in model.state_dict().items():

        module_name = name.rsplit(
            ".",
            1,
        )[0] if "." in name else ""

        if module_name in quantized_names:
            continue

        # Do not save GPTQ internal buffers twice.
        if name.endswith(
            (
                ".qweight",
                ".qzeros",
                ".scales",
                ".g_idx",
            )
        ):
            continue

        dense_state[name] = (
            tensor.detach()
            .cpu()
        )

    payload = {
        "format": FORMAT,
        "version": 1,
        "model_name": model_name,
        "metadata": metadata,
        "quantization": {
            "bits": BITS,
            "group_size": 128,
            "scheme": "GPTQ_V2",
        },
        "sparse_layers": state,
        "dense_state": dense_state,
    }

    torch.save(
        payload,
        output_path,
    )

    return output_path.stat().st_size


def load_sparse_gptq_checkpoint(
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Load a 2:4-aware GPTQ checkpoint."""

    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise ValueError(
            "Invalid sparse GPTQ checkpoint."
        )

    if payload.get("format") != FORMAT:
        raise ValueError(
            f"Unsupported checkpoint format: "
            f"{payload.get('format')!r}"
        )

    return payload


def reconstruct_state_dict(
    payload: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Reconstruct dense BF16 HF state_dict."""

    state_dict = {
        name: tensor
        for name, tensor in payload[
            "dense_state"
        ].items()
    }

    for name, entry in payload[
        "sparse_layers"
    ].items():

        weight, bias = _decode_sparse_gptq(
            entry
        )

        state_dict[
            f"{name}.weight"
        ] = weight

        if bias is not None:
            state_dict[
                f"{name}.bias"
            ] = bias

    return state_dict