#!/usr/bin/env python3
"""Pick a LoRA checkpoint by solving held-out problems under course sampling.

Each candidate, and the base model as a reference, is merged into a temporary
restored checkpoint and evaluated on the dev problems. A candidate must beat
the base model without leaving more responses unfinished or running longer.
Finished evaluations are reused, so rerunning the command resumes.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Sequence

EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALUATION_DIR.parent
sys.path[:0] = [str(PROJECT_ROOT), str(EVALUATION_DIR)]

from cache_env import configure_hf_cache

configure_hf_cache()

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*register_constant.*Enum subclasses.*",
)


BASE_NAME = "base"
# Course eval environment, unless the caller set its own.
EVAL_ENVIRONMENT = {
    "MAX_CONCURRENCY": "120",
    "EVAL_GPU_MEMORY_UTILIZATION": "0.45",
    "EVAL_MAX_NUM_SEQS": "120",
}


def pick_best(results: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """
    Choose the candidate to ship, or None when the base model should stay.

    Ties on correct answers go to the earliest checkpoint, the one that has
    drifted least from the base model.
    """

    by_name = {result["name"]: result for result in results}
    base = by_name[BASE_NAME]

    eligible = [
        result
        for result in results
        if result["name"] != BASE_NAME
        and result["num_correct"] > base["num_correct"]
        and result["no_think_close"] <= base["no_think_close"]
        and result["median_response_chars"] <= base["median_response_chars"]
    ]

    if not eligible:
        return None

    return min(
        eligible,
        key=lambda result: (-result["num_correct"], result["name"]),
    )


def _export_merged(adapter: str | None, output: str) -> None:
    """Write a restored checkpoint; a child process so GPU memory is freed."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from submission.compression.recipe import (
        CompressionRecipe,
        _copy_original_model_config,
        _copy_processor_assets,
    )
    from submission.recovery.transfer_learning import merge_adapter

    recipe = CompressionRecipe.from_default_config()
    base_model = recipe.settings.model.base_model
    source = snapshot_download(repo_id=base_model, local_files_only=True)

    model = recipe.model_io.load_model(source)

    if adapter is not None:
        model = merge_adapter(model, Path(adapter))

    _copy_original_model_config(source, output)
    restored = recipe.model_io.restore_multimodal_model(
        output,
        model.state_dict(),
    )
    recipe.model_io.save_model(restored, output)

    AutoTokenizer.from_pretrained(
        source,
        trust_remote_code=recipe.settings.model.trust_remote_code,
    ).save_pretrained(output)
    _copy_processor_assets(source, output)


def _run_in_child(adapter: Path | None, output: Path) -> None:
    context = multiprocessing.get_context("spawn")
    process = context.Process(
        target=_export_merged,
        args=(None if adapter is None else str(adapter), str(output)),
    )
    process.start()
    process.join()

    if process.exitcode != 0:
        raise RuntimeError(
            f"Export of {adapter} failed (exit code {process.exitcode})"
        )


def evaluate_candidate(
    name: str,
    adapter: Path | None,
    *,
    dev_file: Path,
    work_dir: Path,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Evaluate one candidate on the dev set, reusing a finished result."""
    result_dir = work_dir / "results" / name
    result_file = result_dir / "math_dev.json"

    if not result_file.is_file():
        checkpoint = work_dir / "checkpoints" / name
        shutil.rmtree(checkpoint, ignore_errors=True)
        checkpoint.mkdir(parents=True)

        _run_in_child(adapter, checkpoint)

        subprocess.run(
            [
                sys.executable,
                str(EVALUATION_DIR / "run_eval.py"),
                "--model", str(checkpoint),
                "--benchmarks", "math_dev",
                "--math-dev-file", str(dev_file),
                "--output-dir", str(result_dir),
                "--max-new-tokens", str(max_new_tokens),
            ],
            check=True,
            env={**EVAL_ENVIRONMENT, **os.environ},
        )

        # Each restored checkpoint is about 9 GB.
        shutil.rmtree(checkpoint)

    payload = json.loads(result_file.read_text(encoding="utf-8"))

    return {
        "name": name,
        "adapter": None if adapter is None else str(adapter),
        "num_correct": payload["summary"]["num_correct"],
        "parse_rate": payload["summary"]["parse_rate"],
        **payload["extra"]["response_stats"],
    }


def parse_args() -> argparse.Namespace:
    from submission.compression.utils import load_settings

    settings = load_settings()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapters-dir",
        type=Path,
        default=settings.project_root / settings.finetune.adapters_dir,
    )
    parser.add_argument(
        "--dev-file",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "math_transcripts" / "dev.jsonl",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "temp" / "adapter_selection",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32000)
    return parser.parse_args()


def main() -> None:
    from submission.recovery.transfer_learning import checkpoint_dirs

    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[str, Path | None]] = [(BASE_NAME, None)]
    candidates += [
        (path.name, path)
        for path in checkpoint_dirs(args.adapters_dir)
    ]

    if len(candidates) == 1:
        raise FileNotFoundError(f"No adapter checkpoints in {args.adapters_dir}")

    results = []

    for name, adapter in candidates:
        print(f"[select] Evaluating {name}", flush=True)
        results.append(
            evaluate_candidate(
                name,
                adapter,
                dev_file=args.dev_file,
                work_dir=args.work_dir,
                max_new_tokens=args.max_new_tokens,
            )
        )
        print(f"[select] {results[-1]}", flush=True)

    best = pick_best(results)

    (args.work_dir / "selection.json").write_text(
        json.dumps({"best": best, "results": results}, indent=2),
        encoding="utf-8",
    )

    if best is None:
        print("[select] No checkpoint beat the base model; keep finetune.enabled: False")
    else:
        print(f"[select] Best: {best['name']}. Set finetune.adapter_path: {best['adapter']}")


if __name__ == "__main__":
    main()
