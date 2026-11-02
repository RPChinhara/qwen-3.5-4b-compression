#!/usr/bin/env python3
"""Copy a compressed checkpoint with every output logit multiplied by a factor.

Only the bytes of the final norm change, so all other tensors stay identical.
Handles plain ``model.safetensors`` and ``model.czip`` checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from evaluation.sharpen_logits import NORM_NAMES, sharpened
from submission.io.czip import decompress_czip, write_czip


CZIP_FILENAME = "model.czip"
WEIGHTS_FILENAME = "model.safetensors"


def patch_norm(weights: Path, factor: float) -> str:
    """Sharpen the bfloat16 final norm of a safetensors file in place."""
    with weights.open("r+b") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_size))
        keys = [key for key in header if key in NORM_NAMES]

        if len(keys) != 1:
            raise ValueError(f"Expected one final norm, found {keys}")

        entry = header[keys[0]]

        if entry["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 norm, found {entry['dtype']}")

        start, end = entry["data_offsets"]
        file.seek(8 + header_size + start)
        raw = bytearray(file.read(end - start))
        weight = torch.frombuffer(raw, dtype=torch.bfloat16).clone()
        file.seek(8 + header_size + start)
        file.write(sharpened(weight, factor).view(torch.uint16).numpy().tobytes())

    return keys[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=float, required=True)
    args = parser.parse_args()

    if (args.source / CZIP_FILENAME).is_file():
        shutil.copytree(
            args.source,
            args.output,
            ignore=shutil.ignore_patterns(CZIP_FILENAME),
        )

        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp_dir:
            payload = Path(temp_dir) / "payload.safetensors"
            decompress_czip(args.source / CZIP_FILENAME, payload)
            key = patch_norm(payload, args.factor)
            write_czip(payload, args.output / CZIP_FILENAME)
    else:
        shutil.copytree(args.source, args.output)
        key = patch_norm(args.output / WEIGHTS_FILENAME, args.factor)

    print(f"Sharpened {key} by {args.factor}: {args.output}")


if __name__ == "__main__":
    main()
