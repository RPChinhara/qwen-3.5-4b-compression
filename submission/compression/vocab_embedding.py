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
from .utils import get_logger


LOGGER = get_logger("compression.vocab_embedding")

CZIP_FILENAME = "model.czip"
WEIGHTS_FILENAME = "model.safetensors"
IDS_NAME = "vocab_embedding.ids"
QWEIGHT_NAME = "vocab_embedding.qweight"
SCALES_NAME = "vocab_embedding.scales"
ROWS_NAME = "vocab_embedding.rows"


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


def pack_vocab_checkpoint(
    checkpoint_dir: str | Path,
    keep_file: str | Path,
) -> None:
    """Rewrite a dense GPTQ directory so its weights live in ``model.czip``."""
    directory = Path(checkpoint_dir)
    weights = directory / WEIGHTS_FILENAME

    state_dict = load_file(weights)
    compact_embedding(state_dict, load_keep_ids(keep_file))

    compact = directory / "compact.safetensors.tmp"
    save_file(state_dict, compact, metadata={"format": "pt"})
    del state_dict

    write_czip(compact, directory / CZIP_FILENAME)
    compact.unlink()
    weights.unlink()

    LOGGER.info(
        "Wrote %s: %d bytes",
        directory / CZIP_FILENAME,
        (directory / CZIP_FILENAME).stat().st_size,
    )


def unpack_vocab_checkpoint(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
) -> None:
    """Expand ``model.czip`` into a dense GPTQ directory at ``output_dir``."""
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
    save_file(state_dict, weights, metadata={"format": "pt"})
    compact.unlink()
