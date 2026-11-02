"""Round the packed codes of some 8-bit GPTQ layers to 7-bit precision.

GPTQ's 7-bit packing is not byte aligned, so DEFLATE saves nothing on it. Keeping
8-bit storage with an even code in every byte stays aligned and costs about one
bit less per weight. Restoring needs no change, since these are valid 8-bit codes.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np


def round_to_even(codes: np.ndarray) -> np.ndarray:
    """Round odd codes to the nearest multiple of 4, so the mean does not shift."""
    wide = codes.astype(np.int16)
    odd = (wide & 1) == 1
    wide[odd & ((wide & 2) == 0)] -= 1
    wide[odd & ((wide & 2) == 2)] += 1
    return np.minimum(wide, 254).astype(np.uint8)


def round_codes(weights: Path, suffix: str) -> int:
    """Round every matching tensor of a safetensors file in place."""
    with weights.open("r+b") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_size))
        names = [name for name in header if name.endswith(suffix)]

        for name in names:
            start, end = header[name]["data_offsets"]
            file.seek(8 + header_size + start)
            codes = np.frombuffer(file.read(end - start), dtype=np.uint8)
            file.seek(8 + header_size + start)
            file.write(round_to_even(codes).tobytes())

    return len(names)


def round_checkpoint(directory: str | Path, suffix: str) -> int:
    """Round a saved safetensors checkpoint, which may hold several shards."""
    count = sum(
        round_codes(path, suffix)
        for path in sorted(Path(directory).glob("*.safetensors"))
    )

    if count == 0:
        raise ValueError(f"No tensor ends with {suffix!r} in {directory}")

    return count
