#!/usr/bin/env python3
"""Copy an 8-bit GPTQ czip checkpoint with some layers rounded to 7-bit precision.

GPTQ's 7-bit packing is not byte aligned, so DEFLATE saves nothing on it. Keeping
8-bit storage with an even code in every byte stays aligned and costs about one
bit less per weight. Restoring needs no change, since these are valid 8-bit codes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import numpy as np

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from submission.io.czip import decompress_czip, write_czip


CZIP_FILENAME = "model.czip"
ZERO_CODE = 128


def round_to_even(codes: np.ndarray) -> np.ndarray:
    """Round odd codes to the nearest multiple of 4, so the mean does not shift."""
    wide = codes.astype(np.int16)
    odd = (wide & 1) == 1
    wide[odd & ((wide & 2) == 0)] -= 1
    wide[odd & ((wide & 2) == 2)] += 1
    return np.minimum(wide, 254).astype(np.uint8)


def trim(payload: Path, suffix: str) -> int:
    """Round the packed codes of every matching layer in place."""
    with payload.open("r+b") as file:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suffix", default="mlp.gate_proj.qweight")
    args = parser.parse_args()

    shutil.copytree(
        args.source,
        args.output,
        ignore=shutil.ignore_patterns(CZIP_FILENAME),
    )

    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp_dir:
        payload = Path(temp_dir) / "payload.safetensors"
        decompress_czip(args.source / CZIP_FILENAME, payload)
        count = trim(payload, args.suffix)
        write_czip(payload, args.output / CZIP_FILENAME)

    print(f"Rounded {count} tensors: {args.output}")


if __name__ == "__main__":
    main()
