#!/usr/bin/env python3
"""Print a run's course size_frac and HMMT score."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from measure_checkpoint_bits import measure_bits

# Course denominator: size_frac = compressed text GiB / original text GiB.
ORIGINAL_TEXT_GB = 8.0585


def main() -> None:
    checkpoint, results = Path(sys.argv[1]), Path(sys.argv[2])

    text_gb = measure_bits(checkpoint)["other"]["bytes"] / 1024**3

    with results.open("r", encoding="utf-8") as file:
        report = json.load(file)

    summary = report["summary"]
    responses = [row["response"] for row in report["predictions"]]
    unclosed = sum("</think>" not in response for response in responses)

    print(f"checkpoint:  {checkpoint}")
    print(f"size_frac:   {text_gb / ORIGINAL_TEXT_GB:.6f}")
    print(f"HMMT:        {summary['num_correct']}/{summary['num_examples']}")
    print(f"answered:    {summary['num_parsed']}/{summary['num_examples']}")
    print(f"no </think>: {unclosed}/{summary['num_examples']}")


if __name__ == "__main__":
    main()
