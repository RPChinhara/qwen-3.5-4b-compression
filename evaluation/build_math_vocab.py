#!/usr/bin/env python3
"""Choose the token rows kept by the math-vocabulary embedding.

Keeps every token in the generated transcripts, the most frequent NuminaMath
tokens, all special tokens and printable ASCII. The eval problems are not used.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_REPOSITORY_ROOT), str(_REPOSITORY_ROOT / "evaluation")]

from cache_env import configure_hf_cache

configure_hf_cache()

from datasets import load_dataset
from transformers import AutoTokenizer


BATCH_SIZE = 2000


def count_tokens(tokenizer, texts: list[str]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for start in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(texts[start:start + BATCH_SIZE], add_special_tokens=False)
        for ids in batch["input_ids"]:
            counts.update(ids)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--transcripts", type=Path, default=Path("datasets/math_transcripts/attempts.jsonl"))
    parser.add_argument("--dataset", default="AI-MO/NuminaMath-1.5")
    parser.add_argument("--dataset-tokens", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=Path("submission/configs/math_vocab.json"))
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    with args.transcripts.open("r", encoding="utf-8") as file:
        responses = [json.loads(line)["response"] for line in file]
    keep = set(count_tokens(tokenizer, responses))

    dataset = load_dataset(args.dataset, split="train")
    counts = count_tokens(tokenizer, [text or "" for text in dataset["problem"]])
    counts += count_tokens(tokenizer, [text or "" for text in dataset["solution"]])
    keep |= {token for token, _ in counts.most_common(args.dataset_tokens)}

    keep |= set(tokenizer.added_tokens_decoder)
    for code in range(32, 127):
        keep.update(tokenizer(chr(code), add_special_tokens=False)["input_ids"])

    args.output.write_text(json.dumps(sorted(keep)), encoding="utf-8")
    print(f"[vocab] Kept {len(keep)} tokens in {args.output}")


if __name__ == "__main__":
    main()
