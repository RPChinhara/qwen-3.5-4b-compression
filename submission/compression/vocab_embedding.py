"""Math-vocabulary embedding and CZIP packing for dense GPTQ checkpoints.

Only the listed token rows are kept, as per-row INT8 or, at 4 bits, as codes
with a float16 scale per (row, group). Every other row restores to zero, so those tokens read as empty input and, through the tied output head,
score a logit of 0, which keeps them out of top-k sampling.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from ..io.czip import decompress_czip, write_czip
from .embedding import QuantizedEmbedding, TENSOR_NAME, dequantize_embedding, quantize_embedding
from .rotation import Rotations
import zlib

from .lowbit import (
    MIN_SCALE,
    PLANES,
    LowBitWeight,
    pack_planes,
    unpack_planes,
    code_range,
    dequantize_codes,
    pack_codes,
    quantize_codes,
    unpack_codes,
)
from .utils import get_logger


LOGGER = get_logger("compression.vocab_embedding")

CZIP_FILENAME = "model.czip"
WEIGHTS_FILENAME = "model.safetensors"
IDS_NAME = "vocab_embedding.ids"
QWEIGHT_NAME = "vocab_embedding.qweight"
SCALES_NAME = "vocab_embedding.scales"
ROWS_NAME = "vocab_embedding.rows"
# Present only for low-bit rows: bits, group size.
FORMAT_NAME = "vocab_embedding.format"
# Scale shrink factors tried per group; each group keeps the lowest error.
CLIP_FACTORS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)
LOW_BIT_NAME = "low_bit.format"
LOW_BIT_CODES = ".qcodes"
LOW_BIT_SCALES = ".qscales"
LOW_BIT_SHAPE = ".qshape"
LOW_BIT_BITS = ".qbits"
LOW_BIT_GROUP = ".qgroup"
LOW_BIT_KEEP = ".qkeep"
LOW_BIT_KEEP_DIM = ".qkeepdim"
LOW_BIT_FULL_SHAPE = ".qfull"
LOW_BIT_PLANE = ".qplane."


def load_keep_ids(keep_file: str | Path) -> torch.Tensor:
    """Read the sorted, unique token ids to keep."""
    with Path(keep_file).open("r", encoding="utf-8") as file:
        ids = json.load(file)
    return torch.tensor(sorted(set(ids)), dtype=torch.int32)


def clipped_scales(
    weight: torch.Tensor,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    """Symmetric scale per (row, group), shrunk to the lowest squared error."""
    rows, columns = weight.shape
    low, high = code_range(bits)
    groups = weight.reshape(rows, columns // group_size, group_size)
    largest = groups.abs().amax(dim=2, keepdim=True)

    best_scales = best_error = None
    for factor in CLIP_FACTORS:
        scales = (
            (2 * largest / ((1 << bits) - 1) * factor)
            .clamp_min(MIN_SCALE)
            .to(torch.float16)
            .to(torch.float32)
        )
        error = (
            ((groups / scales).round().clamp(low, high) * scales - groups)
            .square()
            .sum(dim=2, keepdim=True)
        )
        if best_scales is None:
            best_scales, best_error = scales, error
        else:
            better = error < best_error
            best_scales = torch.where(better, scales, best_scales)
            best_error = torch.where(better, error, best_error)

    return best_scales.squeeze(2)


def compact_embedding(
    state_dict: dict[str, torch.Tensor],
    keep_ids: torch.Tensor,
    *,
    bits: int = 8,
    group_size: int = 128,
) -> None:
    """Replace the dense embedding in ``state_dict`` with its kept rows."""
    weight = state_dict.pop(TENSOR_NAME)
    kept = weight[keep_ids.long()]
    state_dict[IDS_NAME] = keep_ids
    state_dict[ROWS_NAME] = torch.tensor([weight.shape[0]], dtype=torch.int64)

    if bits == 8:
        quantized = quantize_embedding(kept)
        state_dict[QWEIGHT_NAME] = quantized.qweight
        state_dict[SCALES_NAME] = quantized.scales
        return

    kept = kept.float()
    scales = clipped_scales(kept, bits, group_size)
    state_dict[QWEIGHT_NAME] = pack_codes(
        quantize_codes(kept, scales, bits, group_size),
        bits,
    )
    state_dict[SCALES_NAME] = scales.to(torch.float16)
    state_dict[FORMAT_NAME] = torch.tensor([bits, group_size], dtype=torch.int64)


def expand_embedding(
    state_dict: dict[str, torch.Tensor],
) -> None:
    """Rebuild the dense BF16 embedding, with dropped rows at zero."""
    keep_ids = state_dict.pop(IDS_NAME).long()
    qweight = state_dict.pop(QWEIGHT_NAME)
    scales = state_dict.pop(SCALES_NAME)
    rows = int(state_dict.pop(ROWS_NAME).item())

    if FORMAT_NAME in state_dict:
        bits, group_size = state_dict.pop(FORMAT_NAME).tolist()
        shape = (keep_ids.shape[0], scales.shape[1] * group_size)
        kept = dequantize_codes(
            unpack_codes(qweight, shape, bits),
            scales,
            group_size,
        )
    else:
        kept = dequantize_embedding(
            QuantizedEmbedding(
                qweight=qweight,
                scales=scales,
                original_shape=(qweight.shape[0], qweight.shape[1]),
                original_dtype=torch.bfloat16,
            )
        )
    weight = torch.zeros(rows, kept.shape[1], dtype=torch.bfloat16)
    weight[keep_ids] = kept
    state_dict[TENSOR_NAME] = weight


def _write_compact(
    directory: Path,
    state_dict: dict[str, torch.Tensor],
) -> None:
    compact = directory / "compact.safetensors.tmp"
    save_file(state_dict, compact, metadata={"format": "pt"})
    state_dict.clear()

    write_czip(compact, directory / CZIP_FILENAME)
    compact.unlink()

    LOGGER.info(
        "Wrote %s: %d bytes",
        directory / CZIP_FILENAME,
        (directory / CZIP_FILENAME).stat().st_size,
    )


def pack_vocab_checkpoint(
    checkpoint_dir: str | Path,
    keep_file: str | Path,
    *,
    bits: int = 8,
    group_size: int = 128,
) -> None:
    """Rewrite a dense GPTQ directory so its weights live in ``model.czip``."""
    directory = Path(checkpoint_dir)
    # Large checkpoints, such as 8-bit GPTQ, are saved as several shards.
    shards = sorted(directory.glob("model*.safetensors"))

    if not shards:
        raise FileNotFoundError(f"No safetensors weights in {directory}")

    state_dict = {}

    for shard in shards:
        state_dict.update(load_file(shard))

    compact_embedding(
        state_dict,
        load_keep_ids(keep_file),
        bits=bits,
        group_size=group_size,
    )

    _write_compact(directory, state_dict)

    for shard in shards:
        shard.unlink()

    (directory / (WEIGHTS_FILENAME + ".index.json")).unlink(missing_ok=True)


def pack_low_bit_checkpoint(
    checkpoint_dir: str | Path,
    state_dict: dict[str, torch.Tensor],
    weights: dict[str, LowBitWeight],
    keep_file: str | Path,
    *,
    bits: int,
    group_size: int,
    embedding_bits: int = 8,
    embedding_group_size: int = 128,
    rotations: Rotations | None = None,
    code_layout: str = "packed",
) -> None:
    """
    Write trained low-bit codes and the other tensors to ``model.czip``.

    With ``rotations``, the codes are in the rotated basis and the signs and
    permutations are stored for the restore. ``code_layout`` "auto" stores
    each layer as packed codes or as planes (``lowbit.pack_planes``),
    whichever DEFLATE makes smaller.
    """
    if code_layout not in ("packed", "auto"):
        raise ValueError(f"Unknown code_layout: {code_layout}")
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)

    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in state_dict.items()
        if name not in weights and name != "lm_head.weight"
    }
    compact_embedding(
        state_dict,
        load_keep_ids(keep_file),
        bits=embedding_bits,
        group_size=embedding_group_size,
    )

    state_dict[LOW_BIT_NAME] = torch.tensor([bits, group_size], dtype=torch.int64)

    if rotations is not None:
        state_dict.update(rotations.state_dict())

    planes_used = 0

    for name, weight in weights.items():
        layer_bits = weight.bits or bits
        # Codes wider than 4 bits (ECQ) exist only as planes.
        packed = pack_codes(weight.codes, layer_bits) if layer_bits in (2, 4) else None
        planes = pack_planes(weight.codes) if code_layout == "auto" or packed is None else None

        if packed is None:
            for plane, value in planes.items():
                state_dict[name + LOW_BIT_PLANE + plane] = value
            planes_used += 1
        elif planes is not None and sum(
            len(zlib.compress(plane.numpy().tobytes(), 9)) for plane in planes.values()
        ) < len(zlib.compress(packed.numpy().tobytes(), 9)):
            for plane, value in planes.items():
                state_dict[name + LOW_BIT_PLANE + plane] = value
            planes_used += 1
        else:
            state_dict[name + LOW_BIT_CODES] = packed
        state_dict[name + LOW_BIT_BITS] = torch.tensor(
            [weight.bits or bits],
            dtype=torch.int64,
        )
        if weight.keep is not None:
            # A mask over the full dimension is smaller than the indices.
            mask = torch.zeros(weight.full_shape[weight.keep_dim], dtype=torch.bool)
            mask[weight.keep.long()] = True
            state_dict[name + LOW_BIT_KEEP] = mask
            state_dict[name + LOW_BIT_KEEP_DIM] = torch.tensor([weight.keep_dim], dtype=torch.int64)
            state_dict[name + LOW_BIT_FULL_SHAPE] = torch.tensor(weight.full_shape, dtype=torch.int64)
        if weight.group_size is not None:
            state_dict[name + LOW_BIT_GROUP] = torch.tensor(
                [weight.group_size],
                dtype=torch.int64,
            )
        state_dict[name + LOW_BIT_SCALES] = weight.scales
        state_dict[name + LOW_BIT_SHAPE] = torch.tensor(
            weight.codes.shape,
            dtype=torch.int64,
        )

    if code_layout == "auto":
        LOGGER.info("Codes as planes in %d of %d layers", planes_used, len(weights))

    _write_compact(directory, state_dict)


def expand_low_bit_weights(
    state_dict: dict[str, torch.Tensor],
) -> None:
    """Rebuild dense BF16 weights from low-bit codes."""
    bits, group_size = state_dict.pop(LOW_BIT_NAME).tolist()
    rotation_keys = [name for name in state_dict if name.startswith("rotation.")]
    rotations = (
        Rotations({name: state_dict.pop(name) for name in rotation_keys})
        if rotation_keys
        else None
    )

    for key in [name for name in state_dict if name.endswith(LOW_BIT_SHAPE)]:
        name = key[:-len(LOW_BIT_SHAPE)]
        shape = tuple(state_dict.pop(key).tolist())
        layer_bits = state_dict.pop(name + LOW_BIT_BITS, None)
        layer_group = state_dict.pop(name + LOW_BIT_GROUP, None)

        if name + LOW_BIT_CODES in state_dict:
            codes = unpack_codes(
                state_dict.pop(name + LOW_BIT_CODES),
                shape,
                bits if layer_bits is None else int(layer_bits.item()),
            )
        else:
            codes = unpack_planes(
                {plane: state_dict.pop(name + LOW_BIT_PLANE + plane) for plane in PLANES},
                shape,
            )

        weight = dequantize_codes(
            codes,
            state_dict.pop(name + LOW_BIT_SCALES),
            group_size if layer_group is None else int(layer_group.item()),
        )

        if rotations is not None:
            # In float32 from the exact grid values, then to BF16 once.
            weight = rotations.unrotate_weight(weight.float()).to(torch.bfloat16)

        if name + LOW_BIT_KEEP in state_dict:
            keep = state_dict.pop(name + LOW_BIT_KEEP).nonzero().squeeze(1)
            keep_dim = int(state_dict.pop(name + LOW_BIT_KEEP_DIM).item())
            full = torch.zeros(
                tuple(state_dict.pop(name + LOW_BIT_FULL_SHAPE).tolist()),
                dtype=weight.dtype,
            )
            weight = full.index_copy(keep_dim, keep, weight)

        state_dict[name] = weight


def unpack_vocab_checkpoint(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
) -> bool:
    """
    Expand ``model.czip`` at ``output_dir``.

    Returns True when the result is already plain weights, and False when it
    is a dense GPTQ directory.
    """
    source = Path(checkpoint_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    for item in source.iterdir():
        if item.is_file() and item.name != CZIP_FILENAME:
            shutil.copy2(item, destination / item.name)

    weights = destination / WEIGHTS_FILENAME
    compact = destination / "compact.safetensors.tmp"
    decompress_czip(source / CZIP_FILENAME, compact)

    with safe_open(compact, framework="pt") as file:
        state_dict = {name: file.get_tensor(name) for name in file.keys()}

    expand_embedding(state_dict)

    low_bit = LOW_BIT_NAME in state_dict

    if low_bit:
        expand_low_bit_weights(state_dict)

    save_file(state_dict, weights, metadata={"format": "pt"})
    compact.unlink()

    return low_bit
