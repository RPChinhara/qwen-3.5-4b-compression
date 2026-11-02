#!/usr/bin/env python3
"""Copy a restored model with every output logit multiplied by a factor.

See ``submission/compression/logit_sharpen.py``. Other weight files are
symlinked, not copied.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from submission.compression.logit_sharpen import find_norm, sharpened


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", type=float, required=True)
    args = parser.parse_args()

    source = args.source.resolve()
    args.output.mkdir(parents=True, exist_ok=False)

    weights, key = find_norm(source)

    for item in source.iterdir():
        if item != weights:
            (args.output / item.name).symlink_to(item)

    state_dict = load_file(weights)
    state_dict[key] = sharpened(state_dict[key], args.factor)
    save_file(state_dict, args.output / weights.name, metadata={"format": "pt"})

    print(f"Sharpened {key} by {args.factor}: {args.output}")


if __name__ == "__main__":
    main()
