"""Math-vocabulary embedding and CZIP packing for dense GPTQ checkpoints.

Only the listed token rows are kept, as per-row INT8. Every other row restores
to zero, so those tokens read as empty input and, through the tied output head,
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
from .lowbit import LowBitWeight, dequantize_codes, pack_codes, unpack_codes
from .utils import get_logger
from .vector_quant import (
    VectorWeight,
    dequantize_vectors,
    pack_vector_codes,
    unpack_vector_codes,
)


LOGGER = get_logger("compression.vocab_embedding")

CZIP_FILENAME = "model.czip"
WEIGHTS_FILENAME = "model.safetensors"
IDS_NAME = "vocab_embedding.ids"
QWEIGHT_NAME = "vocab_embedding.qweight"
SCALES_NAME = "vocab_embedding.scales"
ROWS_NAME = "vocab_embedding.rows"
LOW_BIT_NAME = "low_bit.format"
LOW_BIT_CODES = ".qcodes"
LOW_BIT_SCALES = ".qscales"
LOW_BIT_SHAPE = ".qshape"
LOW_BIT_BITS = ".qbits"
VECTOR_NAME = "vector_quant.format"
VECTOR_CODES = ".vcodes"
VECTOR_CODEBOOK = ".vcodebook"
VECTOR_SCALES = ".vscales"
VECTOR_SHAPE = ".vshape"


def load_keep_ids(keep_file: str | Path) -> torch.Tensor:
    """Read the sorted, unique token ids to keep."""
    with Path(keep_file).open("r", encoding="utf-8") as file:
        ids = json.load(file)
    return torch.tensor(sorted(set(ids)), dtype=torch.int32)


def compact_embedding(
    state_dict: dict[str, torch.Tensor],
    keep_ids: torch.Tensor,
) -> None:
    """Replace the dense embedding in ``state_dict`` with its kept INT8 rows."""
    weight = state_dict.pop(TENSOR_NAME)
    quantized = quantize_embedding(weight[keep_ids.long()])
    state_dict[IDS_NAME] = keep_ids
    state_dict[QWEIGHT_NAME] = quantized.qweight
    state_dict[SCALES_NAME] = quantized.scales
    state_dict[ROWS_NAME] = torch.tensor([weight.shape[0]], dtype=torch.int64)


def expand_embedding(
    state_dict: dict[str, torch.Tensor],
) -> None:
    """Rebuild the dense BF16 embedding, with dropped rows at zero."""
    keep_ids = state_dict.pop(IDS_NAME).long()
    qweight = state_dict.pop(QWEIGHT_NAME)
    scales = state_dict.pop(SCALES_NAME)
    rows = int(state_dict.pop(ROWS_NAME).item())

    kept = dequantize_embedding(
        QuantizedEmbedding(
            qweight=qweight,
            scales=scales,
            original_shape=(qweight.shape[0], qweight.shape[1]),
            original_dtype=torch.bfloat16,
        )
    )
    weight = torch.zeros(rows, qweight.shape[1], dtype=torch.bfloat16)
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

    compact_embedding(state_dict, load_keep_ids(keep_file))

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
) -> None:
    """Write trained low-bit codes and the other tensors to ``model.czip``."""
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)

    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in state_dict.items()
        if name not in weights and name != "lm_head.weight"
    }
    compact_embedding(state_dict, load_keep_ids(keep_file))

    state_dict[LOW_BIT_NAME] = torch.tensor([bits, group_size], dtype=torch.int64)

    for name, weight in weights.items():
        state_dict[name + LOW_BIT_CODES] = pack_codes(weight.codes, weight.bits or bits)
        state_dict[name + LOW_BIT_BITS] = torch.tensor(
            [weight.bits or bits],
            dtype=torch.int64,
        )
        state_dict[name + LOW_BIT_SCALES] = weight.scales
        state_dict[name + LOW_BIT_SHAPE] = torch.tensor(
            weight.codes.shape,
            dtype=torch.int64,
        )

    _write_compact(directory, state_dict)


def pack_vector_checkpoint(
    checkpoint_dir: str | Path,
    state_dict: dict[str, torch.Tensor],
    weights: dict[str, VectorWeight],
    keep_file: str | Path,
    *,
    code_bits: int,
) -> None:
    """Write vector-quantized weights and the other tensors to ``model.czip``."""
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)

    state_dict = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in state_dict.items()
        if name not in weights and name != "lm_head.weight"
    }
    compact_embedding(state_dict, load_keep_ids(keep_file))

    state_dict[VECTOR_NAME] = torch.tensor([code_bits], dtype=torch.int64)

    for name, weight in weights.items():
        state_dict[name + VECTOR_CODES] = pack_vector_codes(weight.codes, code_bits)
        state_dict[name + VECTOR_CODEBOOK] = weight.codebook
        state_dict[name + VECTOR_SCALES] = weight.scales
        state_dict[name + VECTOR_SHAPE] = torch.tensor(
            [*weight.shape, weight.codes.numel()],
            dtype=torch.int64,
        )

    _write_compact(directory, state_dict)


def expand_low_bit_weights(
    state_dict: dict[str, torch.Tensor],
) -> None:
    """Rebuild dense BF16 weights from low-bit codes."""
    bits, group_size = state_dict.pop(LOW_BIT_NAME).tolist()

    for key in [name for name in state_dict if name.endswith(LOW_BIT_CODES)]:
        name = key[:-len(LOW_BIT_CODES)]
        shape = tuple(state_dict.pop(name + LOW_BIT_SHAPE).tolist())
        layer_bits = state_dict.pop(name + LOW_BIT_BITS, None)
        state_dict[name] = dequantize_codes(
            unpack_codes(
                state_dict.pop(key),
                shape,
                bits if layer_bits is None else int(layer_bits.item()),
            ),
            state_dict.pop(name + LOW_BIT_SCALES),
            group_size,
        )


def expand_vector_weights(
    state_dict: dict[str, torch.Tensor],
) -> None:
    """Rebuild dense BF16 weights from vector codes."""
    code_bits = int(state_dict.pop(VECTOR_NAME).item())

    for key in [name for name in state_dict if name.endswith(VECTOR_CODES)]:
        name = key[:-len(VECTOR_CODES)]
        rows, columns, count = state_dict.pop(name + VECTOR_SHAPE).tolist()
        state_dict[name] = dequantize_vectors(
            VectorWeight(
                codes=unpack_vector_codes(state_dict.pop(key), count, code_bits),
                codebook=state_dict.pop(name + VECTOR_CODEBOOK),
                scales=state_dict.pop(name + VECTOR_SCALES),
                shape=(rows, columns),
            )
        )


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
    vector = VECTOR_NAME in state_dict

    if low_bit:
        expand_low_bit_weights(state_dict)

    if vector:
        expand_vector_weights(state_dict)

    save_file(state_dict, weights, metadata={"format": "pt"})
    compact.unlink()

    return low_bit or vector
