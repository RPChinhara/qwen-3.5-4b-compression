"""2:4-aware GPTQ checkpoint storage using safetensors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from safetensors.torch import load_file, save_file

from .embedding import (
    QuantizedEmbeddingINT4,
    dequantize_embedding_int4,
)


FORMAT = "cs6013_sparse_2_4_gptq_v2"
BITS = 4
PACK_BITS = 32
PACK_FACTOR = PACK_BITS // BITS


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

    np_values = (
        values.detach()
        .cpu()
        .to(torch.uint8)
        .flatten()
        .numpy()
    )

    if np_values.size == 0:
        return torch.empty(0, dtype=torch.uint8)

    if np.any(np_values > 7):
        raise ValueError("3-bit values must be in [0, 7].")

    n = np_values.size
    n_bytes = (n * 3 + 7) // 8
    padded_n = ((n + 7) // 8) * 8

    if padded_n != n:
        np_values = np.pad(
            np_values,
            (0, padded_n - n),
            constant_values=0,
        )

    groups = np_values.reshape(-1, 8).astype(np.uint32)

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
    """Unpack a dense 3-bit byte stream."""
    import numpy as np

    packed_np = (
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
    padded[: packed_np.size] = packed_np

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

    codes = codes.reshape(
        packed_rows,
        out_features,
        PACK_FACTOR,
    )

    codes = codes.permute(
        0,
        2,
        1,
    ).reshape(
        packed_rows * PACK_FACTOR,
        out_features,
    )

    codes = codes[:in_features]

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
    """Convert a [out, in] 2:4 keep mask into pattern codes."""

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

    qweight = module.qweight
    if qweight is None:
        raise ValueError(f"{module}: GPTQ weights are missing")

    qcodes = _unpack_gptq_qweight(
        qweight,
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

    scales_tensor = module.scales
    if scales_tensor is None:
        raise ValueError(f"{module}: GPTQ scales are missing")

    groups_count = int(scales_tensor.shape[0])

    qzeros_tensor = module.qzeros
    if qzeros_tensor is None:
        raise ValueError(f"{module}: GPTQ zero points are missing")

    qzeros = _unpack_gptq_qzeros(
        qzeros_tensor,
        groups_count,
        out_features,
    )

    scales = (
        scales_tensor
        .detach()
        .cpu()
        .to(torch.float16)
    )

    if hasattr(module, "g_idx") and module.g_idx is not None:
        g_idx = (
            module.g_idx
            .detach()
            .cpu()
            .to(torch.int32)
        )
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

    module_bias = getattr(
        module,
        "bias",
        None,
    )

    if module_bias is not None:
        bias = (
            module_bias
            .detach()
            .cpu()
            .to(torch.bfloat16)
        )

    return {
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

    input_ids_0 = group_ids * 4 + p0
    input_ids_1 = group_ids * 4 + p1

    g0 = g_idx[input_ids_0]
    g1 = g_idx[input_ids_1]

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

    return (
        weight.to(torch.bfloat16),
        entry.get("bias"),
    )


def _tensor_key(prefix: str, index: int, name: str) -> str:
    """Build a collision-free safetensors key."""
    return f"{prefix}.{index}.{name}"


def _jsonable(value: Any) -> Any:
    """Convert common Torch/Python values into JSON-compatible values."""

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, dict):
        return {
            str(k): _jsonable(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)

def _deduplicate_shared_tensors(
    tensors: dict[str, torch.Tensor],
) -> dict[str, str]:
    """
    Remove duplicate safetensors entries that share the same underlying
    storage and return {alias: canonical_name} mappings.

    Safetensors refuses to save two tensor names that share storage.
    This preserves tied weights such as:

        dense.model.embed_tokens.weight
        dense.lm_head.weight

    by storing only one physical copy.
    """
    aliases: dict[str, str] = {}

    # Storage identity -> canonical tensor name.
    #
    # Include shape and dtype so that two tensors sharing an allocation
    # but representing different logical tensors are not incorrectly
    # treated as aliases.
    seen: dict[
        tuple[int, int, int, int, tuple[int, ...], str],
        str,
    ] = {}

    for name in list(tensors.keys()):
        tensor = tensors[name]

        if not isinstance(tensor, torch.Tensor):
            continue

        storage = tensor.untyped_storage()

        key = (
            storage.data_ptr(),
            int(tensor.storage_offset()),
            tensor.numel(),
            tensor.element_size(),
            tuple(tensor.shape),
            str(tensor.dtype),
        )

        canonical = seen.get(key)

        if canonical is None:
            seen[key] = name
            continue

        aliases[name] = canonical
        del tensors[name]

    return aliases

def _write_model_metadata(
    output_path: Path,
    model_name: str,
    metadata: dict[str, Any],
) -> None:
    """Write HF/GPTQ-style metadata files."""

    config = metadata.get("config")

    if config is None:
        config = {}

    if isinstance(config, str):
        try:
            config = json.loads(config)
        except json.JSONDecodeError:
            config = {}

    (output_path / "config.json").write_text(
        json.dumps(
            _jsonable(config),
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    quantize_config = {
        "bits": BITS,
        "group_size": 128,
        "format": "GPTQ_V2",
        "scheme": "2:4_sparse_gptq",
        "base_model": model_name,
    }

    (output_path / "quantize_config.json").write_text(
        json.dumps(
            quantize_config,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def save_sparse_gptq_checkpoint(
    *,
    model: torch.nn.Module,
    sparse_masks: dict[str, torch.Tensor],
    output_path: str | Path,
    model_name: str,
    metadata: dict[str, Any],
    quantized_embedding: QuantizedEmbeddingINT4 | None = None,
) -> int:
    """
    Save a 2:4-aware GPTQ checkpoint as a safetensors directory.

    Layout:

        compressed.pt/
            model.safetensors
            sparse_manifest.json
            config.json
            quantize_config.json
    """

    output_path = Path(output_path)

    if output_path.exists() and not output_path.is_dir():
        raise FileExistsError(
            f"Checkpoint output must be a directory: {output_path}"
        )

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    modules = dict(
        model.named_modules()
    )

    sparse_entries: dict[str, dict[str, Any]] = {}

    sparse_tensors: dict[str, torch.Tensor] = {}
    dense_tensors: dict[str, torch.Tensor] = {}
    embedding_tensors: dict[str, torch.Tensor] = {}

    sparse_count = 0

    if quantized_embedding is not None:
        embedding_tensors["embedding.int4.qweight"] = (
            quantized_embedding.qweight_packed
            .detach()
            .cpu()
            .contiguous()
        )

        embedding_tensors["embedding.int4.scales"] = (
            quantized_embedding.scales
            .detach()
            .cpu()
            .contiguous()
        )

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

        entry = _extract_sparse_gptq(
            module,
            mask,
        )

        layer_id = sparse_count

        sparse_entries[str(layer_id)] = {
            "name": name,
            "shape": list(entry["shape"]),
            "bits": int(entry["bits"]),
            "group_size": int(entry["group_size"]),
            "qvalue_count": int(entry["qvalue_count"]),
            "qvalue_shape": list(entry["qvalue_shape"]),
            "pattern_count": int(entry["pattern_count"]),
            "pattern_shape": list(entry["pattern_shape"]),
            "qzero_count": int(entry["qzero_count"]),
            "qzero_shape": list(entry["qzero_shape"]),
            "has_bias": entry["bias"] is not None,
        }

        sparse_tensors[
            _tensor_key(
                "sparse",
                layer_id,
                "qvalues",
            )
        ] = entry["qvalues"].contiguous()

        sparse_tensors[
            _tensor_key(
                "sparse",
                layer_id,
                "patterns",
            )
        ] = entry["patterns"].contiguous()

        sparse_tensors[
            _tensor_key(
                "sparse",
                layer_id,
                "scales",
            )
        ] = entry["scales"].contiguous()

        sparse_tensors[
            _tensor_key(
                "sparse",
                layer_id,
                "qzeros",
            )
        ] = entry["qzeros"].contiguous()

        sparse_tensors[
            _tensor_key(
                "sparse",
                layer_id,
                "g_idx",
            )
        ] = entry["g_idx"].contiguous()

        if entry["bias"] is not None:
            sparse_tensors[
                _tensor_key(
                    "sparse",
                    layer_id,
                    "bias",
                )
            ] = entry["bias"].contiguous()

        sparse_count += 1

    quantized_names = {
        entry["name"]
        for entry in sparse_entries.values()
    }

    for name, tensor in model.state_dict().items():

        module_name = (
            name.rsplit(".", 1)[0]
            if "." in name
            else ""
        )

        if (
            module_name in quantized_names
            and name.endswith(".weight")
        ):
            continue

        if name.endswith(
            (
                ".qweight",
                ".qzeros",
                ".scales",
                ".g_idx",
            )
        ):
            continue

        if (
            quantized_embedding is not None
            and name in {
                "model.embed_tokens.weight",
                "lm_head.weight",
            }
        ):
            continue

        dense_tensors[
            f"dense.{name}"
        ] = tensor.detach().cpu().contiguous()

    tensors = {
        **dense_tensors,
        **sparse_tensors,
        **embedding_tensors,
    }

    # Safetensors cannot serialize multiple tensor names that share
    # the same underlying storage. Qwen ties:
    #
    #   model.embed_tokens.weight
    #   lm_head.weight
    #
    # Keep exactly one physical copy and record the other as an alias.
    aliases = _deduplicate_shared_tensors(tensors)

    model_path = output_path / "model.safetensors"

    save_file(
        tensors,
        str(model_path),
        metadata={
            "format": FORMAT,
            "version": "2",
            "model_name": model_name,
        },
    )

    manifest = {
        "format": FORMAT,
        "version": 2,
        "model_name": model_name,
        "quantization": {
            "bits": BITS,
            "group_size": 128,
            "scheme": "GPTQ_V2",
            "sparsity_pattern": "2:4",
        },
        "sparse_layers": sparse_entries,
        "dense_tensor_count": len(
            dense_tensors
        ),
        "metadata": _jsonable(metadata),
        "aliases": aliases,
        "embedding_quantization": (
            {
                "enabled": True,
                "bits": int(quantized_embedding.bits),
                "group_size": int(quantized_embedding.group_size),
                "scheme": quantized_embedding.scheme,
                "original_shape": list(
                    quantized_embedding.original_shape
                ),
                "original_dtype": str(
                    quantized_embedding.original_dtype
                ),
                "qweight_key": "embedding.int4.qweight",
                "scales_key": "embedding.int4.scales",
                "tied_names": [
                    "model.embed_tokens.weight",
                    "lm_head.weight",
                ],
            }
            if quantized_embedding is not None
            else {
                "enabled": False,
            }
        ),
    }

    (output_path / "sparse_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    _write_model_metadata(
        output_path,
        model_name,
        metadata,
    )

    return sum(
        path.stat().st_size
        for path in output_path.rglob("*")
        if path.is_file()
    )


def load_sparse_gptq_checkpoint(
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Load a safetensors-based sparse GPTQ checkpoint."""

    checkpoint_path = Path(
        checkpoint_path
    ).expanduser()

    if checkpoint_path.is_file():
        raise ValueError(
            "Sparse GPTQ checkpoint must be a directory containing "
            "model.safetensors and sparse_manifest.json."
        )

    if not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"Sparse GPTQ checkpoint not found: {checkpoint_path}"
        )

    manifest_path = (
        checkpoint_path / "sparse_manifest.json"
    )

    model_path = (
        checkpoint_path / "model.safetensors"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing sparse manifest: {manifest_path}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing safetensors model: {model_path}"
        )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("format") != FORMAT:
        raise ValueError(
            f"Unsupported checkpoint format: "
            f"{manifest.get('format')!r}"
        )

    tensors = load_file(
        str(model_path),
        device="cpu",
    )

    return {
        "format": FORMAT,
        "version": manifest.get(
            "version",
            2,
        ),
        "model_name": manifest.get(
            "model_name"
        ),
        "metadata": manifest.get(
            "metadata",
            {},
        ),
        "quantization": manifest.get(
            "quantization",
            {},
        ),
        "sparse_layers": manifest.get(
            "sparse_layers",
            {},
        ),
        "dense_tensor_count": manifest.get(
            "dense_tensor_count",
            0,
        ),
        "aliases": manifest.get(
            "aliases",
            {},
        ),
        "_tensors": tensors,
        "embedding_quantization": manifest.get(
            "embedding_quantization",
            {
                "enabled": False,
            },
        ),
    }


def reconstruct_state_dict(
    payload: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Reconstruct dense BF16 HF state_dict."""

    tensors = payload.get("_tensors")

    if tensors is None:
        raise ValueError(
            "Sparse checkpoint tensors are not loaded."
        )

    state_dict: dict[str, torch.Tensor] = {}

    for key, dense_tensor in tensors.items():
        if not key.startswith("dense."):
            continue

        name = key[len("dense."):]
        state_dict[name] = dense_tensor

    # Restore safetensors shared-weight aliases.
    #
    # Example:
    #   dense.lm_head.weight
    #       -> dense.model.embed_tokens.weight
    #
    # We intentionally stored only one physical copy.
    for alias, canonical in payload.get("aliases", {}).items():
        if canonical not in tensors:
            raise ValueError(
                f"Missing canonical tensor for alias: "
                f"{alias} -> {canonical}"
            )

        canonical_name = (
            canonical[len("dense."):]
            if canonical.startswith("dense.")
            else canonical
        )

        alias_name = (
            alias[len("dense."):]
            if alias.startswith("dense.")
            else alias
        )

        if canonical_name not in state_dict:
            raise ValueError(
                f"Canonical tensor not reconstructed: "
                f"{canonical}"
            )

        state_dict[alias_name] = state_dict[canonical_name]

    for layer_id, manifest_entry in payload[
        "sparse_layers"
    ].items():

        layer_id = int(layer_id)

        name = manifest_entry["name"]

        def tensor(name_suffix: str) -> torch.Tensor:
            key = _tensor_key(
                "sparse",
                layer_id,
                name_suffix,
            )

            try:
                return tensors[key]
            except KeyError as exc:
                raise ValueError(
                    f"Missing sparse tensor: {key}"
                ) from exc

        entry = {
            "shape": tuple(
                manifest_entry["shape"]
            ),
            "qvalue_count": int(
                manifest_entry["qvalue_count"]
            ),
            "qvalue_shape": tuple(
                manifest_entry["qvalue_shape"]
            ),
            "pattern_count": int(
                manifest_entry["pattern_count"]
            ),
            "pattern_shape": tuple(
                manifest_entry["pattern_shape"]
            ),
            "qzero_count": int(
                manifest_entry["qzero_count"]
            ),
            "qzero_shape": tuple(
                manifest_entry["qzero_shape"]
            ),
            "qvalues": tensor("qvalues"),
            "patterns": tensor("patterns"),
            "scales": tensor("scales"),
            "qzeros": tensor("qzeros"),
            "g_idx": tensor("g_idx"),
        }

        if manifest_entry.get("has_bias", False):
            entry["bias"] = tensor("bias")
        else:
            entry["bias"] = None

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

    embedding_config = payload.get(
        "embedding_quantization",
        {},
    )

    if embedding_config.get("enabled", False):
        qweight_key = embedding_config.get(
            "qweight_key",
            "embedding.int4.qweight",
        )
        scales_key = embedding_config.get(
            "scales_key",
            "embedding.int4.scales",
        )

        try:
            qweight_packed = tensors[qweight_key]
            scales = tensors[scales_key]
        except KeyError as exc:
            raise ValueError(
                "Sparse checkpoint is missing INT4 embedding tensors."
            ) from exc

        original_shape = tuple(
            embedding_config["original_shape"]
        )

        quantized_embedding = QuantizedEmbeddingINT4(
            qweight_packed=qweight_packed,
            scales=scales,
            original_shape=original_shape,
            original_dtype=torch.bfloat16,
            group_size=int(
                embedding_config.get("group_size", 128)
            ),
            bits=int(
                embedding_config.get("bits", 4)
            ),
            scheme=str(
                embedding_config.get(
                    "scheme",
                    "groupwise_symmetric_int4",
                )
            ),
        )

        weight = dequantize_embedding_int4(
            quantized_embedding,
            dtype=torch.bfloat16,
        )

        tied_names = embedding_config.get(
            "tied_names",
            [
                "model.embed_tokens.weight",
                "lm_head.weight",
            ],
        )

        for name in tied_names:
            state_dict[name] = weight

    return state_dict