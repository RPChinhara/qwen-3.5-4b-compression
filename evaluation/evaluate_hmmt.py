"""Evaluate a model on the CS6013 sample HMMT set.

The prompt, sampling and scoring mirror the course evaluator
(configs/eval_config.yaml and evaluation/common.py in CS6013Fall_ProjectEval),
so a local score is comparable with a submitted one.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from datasets import load_from_disk
from math_verify import parse, verify
from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

from common import EvalExample, EvalPrediction


HMMT_DATASET = Path(__file__).resolve().parent.parent / "datasets" / "CS6013_sample_hmmt"

MATH_INSTRUCTION = (
    "Answer the following mathematics problem. \n"
    "Please reason step by step, but keep the reasoning concise. \n"
    "After reasoning, output the final answer on its own last line using "
    "exactly this format: \\boxed{X}, \n"
    "where X is the final mathematical answer. Generate \\boxed{X} exactly once. \n"
    "Do not write anything after that line.\n"
)

HMMT_SAMPLING: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "seed": 42,
    "enable_thinking": True,
}

_LATEX_CONFIG = LatexExtractionConfig(
    boxed_match_priority=0,
    try_extract_without_anchor=True,
)
_EXPR_CONFIG = ExprExtractionConfig()


def build_math_prompt(problem: str) -> str:
    return f"{MATH_INSTRUCTION}\n\nProblem:\n{problem.strip()}"


def build_hmmt_examples(
    dataset_path: str | Path = HMMT_DATASET,
    limit: int | None = None,
) -> list[EvalExample]:
    dataset = load_from_disk(str(dataset_path))["train"]

    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    return [
        EvalExample(
            example_id=str(row["problem_idx"]),
            prompt=build_math_prompt(row["problem"]),
            gold=str(row["answer"]),
            metadata={},
        )
        for row in dataset
    ]


MATH500_DATASET = Path(__file__).resolve().parent.parent / "datasets" / "math500"


def build_math500_examples(
    dataset_path: str | Path = MATH500_DATASET,
    limit: int | None = None,
) -> list[EvalExample]:
    """MATH-500 (HuggingFaceH4/MATH-500 test split, saved with save_to_disk)."""
    dataset = load_from_disk(str(dataset_path))
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return [
        EvalExample(
            example_id=row["unique_id"],
            prompt=build_math_prompt(row["problem"]),
            gold=row["answer"],
            metadata={"subject": row["subject"], "level": row["level"]},
        )
        for row in dataset
    ]


def build_dev_examples(
    dev_file: str | Path,
    limit: int | None = None,
) -> list[EvalExample]:
    """Held-out problems from evaluation/generate_transcripts.py."""
    with Path(dev_file).open("r", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    return [
        EvalExample(
            example_id=str(index),
            prompt=build_math_prompt(row["problem"]),
            gold=row["answer"],
            metadata={"source": row["source"]},
        )
        for index, row in enumerate(rows[:limit])
    ]


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last balanced \\boxed{...} answer."""
    i = text.rfind(r"\boxed")
    if i < 0:
        return None

    start = text.find("{", i)
    if start < 0:
        return None

    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j].strip()

    return None


def normalize_answer(answer: str) -> str:
    """Normalize common formatting differences."""
    answer = answer.strip()
    answer = answer.strip("$").strip()
    answer = re.sub(r"\\[,;:!]", "", answer)
    answer = answer.replace(r"\left", "")
    answer = answer.replace(r"\right", "")
    answer = re.sub(r"\s+", "", answer)
    answer = answer.replace(r"\dfrac", r"\frac")
    answer = answer.replace(r"\tfrac", r"\frac")
    answer = re.sub(r"(?<=\d),(?=\d)", "", answer)

    if len(answer) >= 2 and answer.startswith("{") and answer.endswith("}"):
        answer = answer[1:-1]

    return answer


def answers_match(prediction: str | None, gold: str) -> bool:
    """Exact match after normalization, else math_verify equivalence."""
    if prediction is None:
        return False

    prediction_normalized = normalize_answer(prediction)
    gold_normalized = normalize_answer(gold)
    extraction_config = [_LATEX_CONFIG, _EXPR_CONFIG]

    # Parsing comes first, as in the course evaluator: a parse error scores
    # False even when the normalized strings are equal.
    try:
        predicted_parsed = parse(
            f"\\({prediction_normalized}\\)",
            extraction_config=extraction_config,
        )
        gold_parsed = parse(
            f"\\({gold_normalized}\\)",
            extraction_config=extraction_config,
        )
    except Exception as exc:
        logging.warning(
            "math-verify failed: prediction=%r gold=%r error=%s",
            prediction,
            gold,
            exc,
        )
        return False

    if prediction_normalized == gold_normalized:
        return True

    if not predicted_parsed or not gold_parsed:
        return False

    try:
        return bool(verify(gold_parsed, predicted_parsed))
    except Exception as exc:
        logging.warning(
            "verify failed: prediction=%r gold=%r error=%s",
            prediction,
            gold,
            exc,
        )
        return False


def run_hmmt_eval(
    examples: Sequence[EvalExample],
    generator: Any,
    *,
    max_new_tokens: int,
    desc: str = "HMMT",
) -> list[EvalPrediction]:
    responses = generator.generate_responses(
        [example.prompt for example in examples],
        max_new_tokens=max_new_tokens,
        batch_size=len(examples),
        desc=desc,
        **HMMT_SAMPLING,
    )

    predictions: list[EvalPrediction] = []

    for example, response in zip(examples, responses):
        response = response.strip()
        prediction = extract_boxed_answer(response)

        predictions.append(
            EvalPrediction(
                example_id=example.example_id,
                gold=example.gold,
                prediction=prediction,
                correct=answers_match(prediction, example.gold),
                response=response,
                metadata=example.metadata,
            )
        )

    return predictions


def response_stats(predictions: Sequence[EvalPrediction]) -> dict[str, float | int]:
    """Reasoning-health numbers used to reject checkpoints."""
    lengths = [len(prediction.response) for prediction in predictions]

    return {
        "no_think_close": sum(
            "</think>" not in prediction.response
            for prediction in predictions
        ),
        "median_response_chars": statistics.median(lengths) if lengths else 0,
    }
