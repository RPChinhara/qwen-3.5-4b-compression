#!/usr/bin/env python3
"""Run HMMT, MATH-500, GPQA Diamond and/or MMLU-Pro evaluations with a shared HF model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    DEFAULT_MODEL,
    configure_logging,
    run_multiple_choice_eval,
    save_results,
    summarize_predictions,
)
from evaluate_gpqa import build_gpqa_examples
from evaluate_hmmt import (
    HMMT_DATASET,
    HMMT_SAMPLING,
    build_dev_examples,
    build_math500_examples,
    build_hmmt_examples,
    response_stats,
    run_hmmt_eval,
)
from evaluate_mmlu_pro import build_mmlu_pro_examples, per_category_accuracy
from vllm_runner import VLLMGenerator

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*register_constant.*Enum subclasses.*",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["hmmt"],
        choices=["hmmt", "math500", "math_dev", "gpqa", "mmlu_pro"],
        help="Which benchmarks to run",
    )
    parser.add_argument(
        "--hmmt-dataset",
        type=Path,
        default=HMMT_DATASET,
        help="Directory of the saved HMMT dataset",
    )
    parser.add_argument(
        "--math-dev-file",
        type=Path,
        default=Path("datasets/math_transcripts/dev.jsonl"),
        help="Held-out problems written by generate_transcripts.py",
    )
    parser.add_argument(
        "--mmlu-categories",
        nargs="*",
        default=["math"],
        help="MMLU-Pro categories (default: math)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32000)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="GPQA and MMLU-Pro only; HMMT uses the course sampling settings",
    )
    parser.add_argument("--limit", type=int, default=None, help="Per-benchmark example limit")
    parser.add_argument("--seed", type=int, default=0, help="GPQA choice-shuffle seed")
    parser.add_argument("--mmlu-split", default="test", choices=["test", "validation"])
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable library logging (transformers/datasets/HF warnings)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generator = VLLMGenerator(
        args.model,
        dtype=args.dtype,
        device_map=args.device_map,
        # Prompt budget (~1k) + generation budget, as in the course eval.sh.
        max_model_len=1000 + args.max_new_tokens,
    )

    try:
        if "hmmt" in args.benchmarks:
            examples = build_hmmt_examples(args.hmmt_dataset, limit=args.limit)
            print(f"[hmmt] Evaluating {len(examples)} examples")
            predictions = run_hmmt_eval(
                examples,
                generator,
                max_new_tokens=args.max_new_tokens,
            )
            summary = summarize_predictions(predictions)
            print(
                f"[hmmt] accuracy={summary['accuracy']:.4f} "
                f"({summary['num_correct']}/{summary['num_examples']}) "
                f"parse_rate={summary['parse_rate']:.4f}"
            )
            save_results(
                args.output_dir / "hmmt.json",
                benchmark="hmmt",
                model_name=args.model,
                summary=summary,
                predictions=predictions,
                extra={
                    "limit": args.limit,
                    "max_new_tokens": args.max_new_tokens,
                    "sampling": HMMT_SAMPLING,
                    "response_stats": response_stats(predictions),
                },
            )

        if "math500" in args.benchmarks:
            examples = build_math500_examples(limit=args.limit)
            print(f"[math500] Evaluating {len(examples)} examples")
            predictions = run_hmmt_eval(
                examples,
                generator,
                max_new_tokens=args.max_new_tokens,
                desc="MATH-500",
            )
            summary = summarize_predictions(predictions)
            print(
                f"[math500] accuracy={summary['accuracy']:.4f} "
                f"({summary['num_correct']}/{summary['num_examples']}) "
                f"parse_rate={summary['parse_rate']:.4f}"
            )
            save_results(
                args.output_dir / "math500.json",
                benchmark="math500",
                model_name=args.model,
                summary=summary,
                predictions=predictions,
                extra={
                    "limit": args.limit,
                    "max_new_tokens": args.max_new_tokens,
                    "sampling": HMMT_SAMPLING,
                    "response_stats": response_stats(predictions),
                },
            )

        if "math_dev" in args.benchmarks:
            examples = build_dev_examples(args.math_dev_file, limit=args.limit)
            print(f"[math_dev] Evaluating {len(examples)} examples")
            predictions = run_hmmt_eval(
                examples,
                generator,
                max_new_tokens=args.max_new_tokens,
                desc="Math dev",
            )
            summary = summarize_predictions(predictions)
            print(
                f"[math_dev] accuracy={summary['accuracy']:.4f} "
                f"({summary['num_correct']}/{summary['num_examples']}) "
                f"parse_rate={summary['parse_rate']:.4f}"
            )
            save_results(
                args.output_dir / "math_dev.json",
                benchmark="math_dev",
                model_name=args.model,
                summary=summary,
                predictions=predictions,
                extra={
                    "limit": args.limit,
                    "max_new_tokens": args.max_new_tokens,
                    "sampling": HMMT_SAMPLING,
                    "response_stats": response_stats(predictions),
                },
            )

        if "gpqa" in args.benchmarks:
            examples = build_gpqa_examples(limit=args.limit, seed=args.seed)
            print(f"[gpqa] Evaluating {len(examples)} examples")
            predictions = run_multiple_choice_eval(
                examples,
                generator,
                None,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                batch_size=args.batch_size,
                valid_letters=["A", "B", "C", "D"],
                desc="GPQA Diamond",
                checkpoint_path=args.output_dir / "gpqa_diamond.responses.jsonl",
            )
            summary = summarize_predictions(predictions)
            print(
                f"[gpqa] accuracy={summary['accuracy']:.4f} "
                f"({summary['num_correct']}/{summary['num_examples']})"
            )
            save_results(
                args.output_dir / "gpqa_diamond.json",
                benchmark="gpqa_diamond",
                model_name=args.model,
                summary=summary,
                predictions=predictions,
                extra={"seed": args.seed, "limit": args.limit},
            )

        if "mmlu_pro" in args.benchmarks:
            examples = build_mmlu_pro_examples(split=args.mmlu_split, categories=args.mmlu_categories, limit=args.limit)
            print(f"[mmlu_pro] Evaluating {len(examples)} examples")
            predictions = run_multiple_choice_eval(
                examples,
                generator,
                None,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                batch_size=args.batch_size,
                desc="MMLU-Pro (Math)"
                if args.mmlu_categories == ["math"]
                else "MMLU-Pro",
                checkpoint_path=args.output_dir / (
                    "mmlu_pro_math.responses.jsonl"
                    if args.mmlu_categories == ["math"]
                    else "mmlu_pro.responses.jsonl"
                ),
            )
            summary = summarize_predictions(predictions)
            category_stats = per_category_accuracy(predictions)
            print(
                f"[mmlu_pro] accuracy={summary['accuracy']:.4f} "
                f"({summary['num_correct']}/{summary['num_examples']})"
            )
            save_results(
                args.output_dir / "mmlu_pro_math.json" if args.mmlu_categories == ["math"] else "mmlu_pro.json" ,
                benchmark="mmlu_pro",
                model_name=args.model,
                summary=summary,
                predictions=predictions,
                extra={
                    "split": args.mmlu_split,
                    "limit": args.limit,
                    "per_category": category_stats,
                },
            )
    finally:
        generator.close()


if __name__ == "__main__":
    main()
