from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.evaluate_hmmt import (
    MATH_INSTRUCTION,
    answers_match,
    build_hmmt_examples,
    build_math_prompt,
    extract_boxed_answer,
    run_hmmt_eval,
)
from evaluation.vllm_runner import VLLMGenerator
from submission.calibration.dataset import _has_chat_fields
from submission.compression.utils import load_settings


COURSE_EVAL = Path("/home/rudrac/CS6013Fall_ProjectEval")
COURSE_OUTPUT = COURSE_EVAL / "outputs" / "25M2573__sample_math.json"


@pytest.mark.parametrize(
    ("prediction", "gold", "expected"),
    [
        ("103", "103", True),
        ("1/576", r"\frac{1}{576}", True),
        (r"1 - \frac{2}{\pi}", r"1-\frac{2}{\pi}", True),
        (r"\frac{9\sqrt{23}}{23}", r"\frac{9 \sqrt{23}}{23}", True),
        ("2/3", r"\frac{4}{9}", False),
        ("100", "20", False),
        (None, r"\frac{448}{3}", False),
    ],
)
def test_answers_match(prediction: str | None, gold: str, expected: bool) -> None:
    assert answers_match(prediction, gold) is expected


def test_extract_boxed_answer_takes_the_last_balanced_box() -> None:
    assert extract_boxed_answer(r"\boxed{1} then \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_boxed_answer(r"\boxed{\frac{1}") is None
    assert extract_boxed_answer("no answer") is None


def test_build_hmmt_examples_matches_the_dataset() -> None:
    examples = build_hmmt_examples()

    assert len(examples) == 120
    assert examples[0].example_id == "0"
    assert examples[0].gold == "-95"
    assert examples[0].prompt.startswith(MATH_INSTRUCTION + "\n\nProblem:\n")


def test_calibration_prompt_matches_the_eval_prompt() -> None:
    settings = load_settings()

    assert settings.calibration.chat_instruction == MATH_INSTRUCTION


@pytest.mark.skipif(not COURSE_EVAL.is_dir(), reason="course evaluator not present")
def test_instruction_matches_the_course_config() -> None:
    yaml = pytest.importorskip("yaml")
    config = yaml.safe_load((COURSE_EVAL / "configs" / "eval_config.yaml").read_text())

    assert config["math_instruction"] == MATH_INSTRUCTION
    assert build_math_prompt(" x ") == f"{config['math_instruction']}\n\nProblem:\nx"


@pytest.mark.skipif(not COURSE_OUTPUT.is_file(), reason="course output not present")
def test_scorer_reproduces_course_results() -> None:
    predictions = json.loads(COURSE_OUTPUT.read_text())["predictions"]

    for row in predictions:
        prediction = extract_boxed_answer(row["response"])

        assert prediction == row["prediction"]
        assert answers_match(prediction, row["gold"]) == row["correct"]


def test_run_hmmt_eval_scores_with_course_sampling() -> None:
    calls: dict[str, object] = {}

    def generate_responses(prompts, **kwargs):
        calls.update(kwargs)
        return [" \\boxed{-95} ", "no box"][: len(prompts)]

    examples = build_hmmt_examples(limit=2)
    predictions = run_hmmt_eval(
        examples,
        SimpleNamespace(generate_responses=generate_responses),
        max_new_tokens=32000,
    )

    assert [p.correct for p in predictions] == [True, False]
    assert [p.prediction for p in predictions] == ["-95", None]
    assert calls["presence_penalty"] == 1.5
    assert calls["temperature"] == 1.0
    assert calls["top_k"] == 20
    assert calls["seed"] == 42
    assert calls["max_new_tokens"] == 32000


def test_sampling_params_forward_course_settings() -> None:
    generator = VLLMGenerator.__new__(VLLMGenerator)
    generator.tokenizer = SimpleNamespace(eos_token_id=7)

    params = generator._sampling_params(
        max_new_tokens=10,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=1.5,
        repetition_penalty=1.0,
        seed=42,
    )

    assert params.top_p == 0.95
    assert params.top_k == 20
    assert params.presence_penalty == 1.5
    assert params.seed == 42
    assert 7 in params.stop_token_ids


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"problem": "p", "solution": "s", "answer": "5"}, True),
        ({"problem": "p", "solution": None, "answer": "5"}, False),
        ({"problem": "p", "solution": "s", "answer": "proof"}, False),
        ({"problem": "p", "solution": "s", "answer": "5", "solution_is_valid": "No"}, False),
    ],
)
def test_chat_calibration_row_filter(row: dict, expected: bool) -> None:
    assert _has_chat_fields(row) is expected
