#!/usr/bin/env python3
"""Copy a compressed checkpoint with every output logit multiplied by a factor.

Only the bytes of the final norm change, so all other tensors stay identical.
Handles plain ``model.safetensors`` and ``model.czip`` checkpoints.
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

from submission.compression.logit_sharpen import patch_norm
from submission.io.czip import decompress_czip, write_czip


CZIP_FILENAME = "model.czip"
WEIGHTS_FILENAME = "model.safetensors"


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
