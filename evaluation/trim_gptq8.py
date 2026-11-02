#!/usr/bin/env python3
"""Copy an 8-bit GPTQ czip checkpoint with some layers rounded to 7-bit precision.

The recipe does this itself when code_rounding is enabled. This handles a
checkpoint that is already packed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from submission.compression.code_rounding import round_codes
from submission.io.czip import decompress_czip, write_czip


CZIP_FILENAME = "model.czip"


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
        count = round_codes(payload, args.suffix)
        write_czip(payload, args.output / CZIP_FILENAME)

    print(f"Rounded {count} tensors: {args.output}")


if __name__ == "__main__":
    main()
