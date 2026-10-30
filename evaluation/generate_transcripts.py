#!/usr/bin/env python3
"""Generate correct reasoning transcripts for math finetuning.

Contest-style NuminaMath problems are answered by the uncompressed model under
the course prompt and sampling. Attempts that reach the dataset answer, close
their reasoning and stop after the box are kept, and the shortest one for each
problem goes to ``train.jsonl``. A held-out set of problems goes to
``dev.jsonl`` for checkpoint selection.

Every response is appended to ``attempts.jsonl`` as it finishes, so rerunning
the same command resumes: only attempts missing from that file are generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from .cache_env import configure_hf_cache
except ImportError:
    from cache_env import configure_hf_cache

configure_hf_cache()

from datasets import load_dataset

from common import DEFAULT_MODEL, configure_logging
from evaluate_hmmt import (
    HMMT_SAMPLING,
    answers_match,
    build_math_prompt,
    extract_boxed_answer,
)
from vllm_runner import VLLMGenerator


CONTEST_SOURCES = frozenset({
    "olympiads",
    "olympiads_ref",
    "aops_forum",
    "amc_aime",
    "cn_contest",
    "inequalities",
    "number_theory",
})
NON_ANSWERS = frozenset({"proof", "notfound", "none", "null"})
MAX_ANSWER_CHARS = 40
# Text allowed after the final box, e.g. a closing "$." or "$$".
MAX_CHARS_AFTER_BOX = 4

ATTEMPTS_FILE = "attempts.jsonl"
RUN_FILE = "run.json"


def _is_contest_problem(row: dict[str, Any]) -> bool:
    answer = row["answer"]
    return (
        str(row["problem_is_valid"]).strip().lower() == "yes"
        and str(row["solution_is_valid"]).strip().lower() == "yes"
        and row["question_type"] == "math-word-problem"
        and row["source"] in CONTEST_SOURCES
        and not row["synthetic"]
        and isinstance(answer, str)
        and 0 < len(answer.strip()) <= MAX_ANSWER_CHARS
        and answer.strip().lower() not in NON_ANSWERS
        and isinstance(row["problem"], str)
        and bool(row["problem"].strip())
    )


def select_problems() -> list[dict[str, str]]:
    """Unique contest problems with short answers."""
    dataset = load_dataset("AI-MO/NuminaMath-1.5", split="train")

    seen: set[str] = set()
    problems: list[dict[str, str]] = []

    for row in dataset.filter(_is_contest_problem):
        problem = row["problem"].strip()
        key = " ".join(problem.lower().split())

        if key in seen:
            continue
        seen.add(key)

        problems.append({
            "problem": problem,
            "answer": row["answer"].strip(),
            "source": row["source"],
            "problem_type": str(row["problem_type"]),
        })

    print(f"[pool] {len(problems)} problems")
    return problems


def keep_attempt(
    response: str,
    answer: str,
    token_count: int,
    max_new_tokens: int,
) -> bool:
    """A finished attempt that closes its reasoning and ends on a correct box."""
    if token_count >= max_new_tokens or "</think>" not in response:
        return False

    box = response.rfind(r"\boxed")
    prediction = extract_boxed_answer(response)

    if box < response.rfind("</think>") or prediction is None:
        return False

    closing = response.find("}", box + len(prediction) + len(r"\boxed{"))
    if len(response) - closing - 1 > MAX_CHARS_AFTER_BOX:
        return False

    return answers_match(prediction, answer)


def shortest_attempts(
    problems: Sequence[dict[str, str]],
    attempts: Sequence[Sequence[str]],
    tokenizer: Any,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep the shortest usable attempt per problem; report what was dropped."""
    kept: list[dict[str, Any]] = []
    stats = Counter()

    for problem, responses in zip(problems, attempts):
        best: dict[str, Any] | None = None

        for response in responses:
            response = response.strip()
            tokens = len(tokenizer(response)["input_ids"])
            stats["attempts"] += 1

            if keep_attempt(response, problem["answer"], tokens, max_new_tokens):
                stats["usable_attempts"] += 1
                if best is None or tokens < best["tokens"]:
                    best = {**problem, "response": response, "tokens": tokens}

        if best is not None:
            kept.append(best)

    stats["problems"] = len(problems)
    stats["problems_kept"] = len(kept)
    return kept, dict(stats)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _problem_key(problem: dict[str, str]) -> str:
    return hashlib.sha256(problem["problem"].encode("utf-8")).hexdigest()


def load_attempts(path: Path) -> dict[tuple[str, int], str]:
    """Read saved responses, dropping a final line cut off by a crash."""
    done: dict[tuple[str, int], str] = {}

    if not path.exists():
        return done

    valid_bytes = 0

    with path.open("rb") as file:
        for line in file:
            if not line.endswith(b"\n"):
                break

            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break

            done[(row["key"], row["attempt"])] = row["response"]
            valid_bytes += len(line)

    if valid_bytes != path.stat().st_size:
        with path.open("rb+") as file:
            file.truncate(valid_bytes)

    return done


def check_run_settings(path: Path, settings: dict[str, Any]) -> None:
    """Refuse to mix attempts generated under different settings."""
    if not path.exists():
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        return

    saved = json.loads(path.read_text(encoding="utf-8"))

    if saved != settings:
        raise ValueError(
            f"{path} was written with {saved}, but this run has {settings}. "
            "Use a new --output-dir, or delete that directory to start over."
        )


def run_attempt(
    generator: Any,
    problems: Sequence[dict[str, str]],
    attempt: int,
    done: dict[tuple[str, int], str],
    log: TextIO,
    *,
    max_new_tokens: int,
    desc: str,
    sampling: Mapping[str, Any],
) -> int:
    """Generate the missing responses of one pass, saving each as it finishes."""
    pending = [
        problem
        for problem in problems
        if (_problem_key(problem), attempt) not in done
    ]

    if not pending:
        return 0

    print(
        f"[transcripts] {desc}: {len(problems) - len(pending)} saved, "
        f"{len(pending)} to generate",
        flush=True,
    )

    def save(index: int, response: str) -> None:
        key = _problem_key(pending[index])
        done[(key, attempt)] = response
        log.write(
            json.dumps(
                {"key": key, "attempt": attempt, "response": response},
                ensure_ascii=False,
            )
            + "\n"
        )
        log.flush()

    generator.generate_responses(
        [build_math_prompt(problem["problem"]) for problem in pending],
        max_new_tokens=max_new_tokens,
        batch_size=len(pending),
        desc=desc,
        on_response=save,
        **sampling,
    )

    return len(pending)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("datasets/math_transcripts"))
    parser.add_argument("--problems", type=int, default=5000)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(verbose=args.verbose)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pool = select_problems()
    random.Random(args.seed).shuffle(pool)

    if len(pool) < args.dev_size + args.problems:
        raise ValueError(
            f"Pool of {len(pool)} is smaller than the "
            f"{args.dev_size} dev + {args.problems} train problems requested"
        )

    # The problem and attempt counts can grow between runs; these cannot.
    check_run_settings(
        args.output_dir / RUN_FILE,
        {
            "model": args.model,
            "seed": args.seed,
            "dev_size": args.dev_size,
            "max_new_tokens": args.max_new_tokens,
            "sampling": HMMT_SAMPLING,
        },
    )

    dev = pool[:args.dev_size]
    train = pool[args.dev_size:args.dev_size + args.problems]
    _write_jsonl(args.output_dir / "dev.jsonl", dev)

    attempts_path = args.output_dir / ATTEMPTS_FILE
    done = load_attempts(attempts_path)
    print(f"[transcripts] resuming with {len(done)} saved responses", flush=True)

    generator = VLLMGenerator(
        args.model,
        dtype=args.dtype,
        max_model_len=1000 + args.max_new_tokens,
    )

    sampling = dict(HMMT_SAMPLING)
    base_seed = sampling.pop("seed")

    try:
        with attempts_path.open("a", encoding="utf-8") as log:
            for attempt in range(args.attempts):
                run_attempt(
                    generator,
                    train,
                    attempt,
                    done,
                    log,
                    max_new_tokens=args.max_new_tokens,
                    desc=f"Transcripts {attempt + 1}/{args.attempts}",
                    sampling={**sampling, "seed": base_seed + attempt},
                )

                kept, stats = shortest_attempts(
                    train,
                    [
                        [
                            done[(_problem_key(problem), number)]
                            for number in range(attempt + 1)
                        ]
                        for problem in train
                    ],
                    generator.tokenizer,
                    args.max_new_tokens,
                )
                _write_jsonl(args.output_dir / "train.jsonl", kept)
                print(
                    f"[transcripts] after attempt {attempt + 1}: {stats}",
                    flush=True,
                )
    finally:
        generator.close()


if __name__ == "__main__":
    main()
