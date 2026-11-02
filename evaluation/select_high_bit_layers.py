#!/usr/bin/env python3
"""List the layers with the most KL per weight, up to a weight budget.

Reads evaluation/layer_sensitivity.py output. The list is what gptq.high_bits_file
keeps at high_bits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", type=Path, default=Path("evaluation/results/queue/layer_sensitivity.json"))
    parser.add_argument("--weights", type=float, required=True, help="Budget in millions of weights")
    parser.add_argument("--output", type=Path, default=Path("submission/configs/high_bit_layers_10pct.json"))
    args = parser.parse_args()

    layers = json.loads(args.sensitivity.read_text(encoding="utf-8"))
    total_kl = sum(layer["kl"] for layer in layers)

    chosen = []
    weights = kl = 0.0
    for layer in sorted(layers, key=lambda row: row["kl"] / row["parameters"], reverse=True):
        if weights + layer["parameters"] > args.weights * 1e6:
            continue
        chosen.append(layer["layer"])
        weights += layer["parameters"]
        kl += layer["kl"]

    args.output.write_text(json.dumps(chosen, indent=0), encoding="utf-8")
    print(f"[layers] {len(chosen)} layers, {weights / 1e6:.1f}M weights, {kl / total_kl:.1%} of KL")


if __name__ == "__main__":
    main()
