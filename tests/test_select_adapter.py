from __future__ import annotations

import json

import pytest

from evaluation.evaluate_hmmt import build_dev_examples, build_math_prompt
from evaluation.select_adapter import BASE_NAME, evaluate_candidate, pick_best


def _result(
    name: str,
    correct: int,
    unfinished: int = 10,
    chars: int = 1000,
) -> dict:
    return {
        "name": name,
        "num_correct": correct,
        "no_think_close": unfinished,
        "median_response_chars": chars,
    }


BASE = _result(BASE_NAME, 100)


def test_picks_the_most_correct_candidate() -> None:
    best = pick_best([BASE, _result("step-000250", 105), _result("step-000500", 110)])

    assert best["name"] == "step-000500"


def test_ties_go_to_the_earliest_checkpoint() -> None:
    best = pick_best([BASE, _result("step-000500", 110), _result("step-000250", 110)])

    assert best["name"] == "step-000250"


@pytest.mark.parametrize(
    "candidate",
    [
        _result("step-000250", 100),
        _result("step-000250", 90),
        _result("step-000250", 120, unfinished=11),
        _result("step-000250", 120, chars=1001),
    ],
)
def test_base_stays_unless_a_candidate_clearly_improves(candidate: dict) -> None:
    assert pick_best([BASE, candidate]) is None


def test_a_finished_evaluation_is_reused(tmp_path) -> None:
    result_dir = tmp_path / "results" / "step-000250"
    result_dir.mkdir(parents=True)
    (result_dir / "math_dev.json").write_text(
        json.dumps(
            {
                "summary": {"num_correct": 7, "parse_rate": 0.5},
                "extra": {
                    "response_stats": {
                        "no_think_close": 2,
                        "median_response_chars": 300,
                    }
                },
            }
        )
    )

    result = evaluate_candidate(
        "step-000250",
        tmp_path / "adapter",
        dev_file=tmp_path / "dev.jsonl",
        work_dir=tmp_path,
        max_new_tokens=100,
    )

    assert result["num_correct"] == 7
    assert result["no_think_close"] == 2


def test_dev_examples_use_the_eval_prompt(tmp_path) -> None:
    dev_file = tmp_path / "dev.jsonl"
    dev_file.write_text(
        "\n".join(
            json.dumps({"problem": f"p{i}", "answer": str(i), "source": "olympiads"})
            for i in range(3)
        )
    )

    examples = build_dev_examples(dev_file)

    assert [example.gold for example in examples] == ["0", "1", "2"]
    assert examples[1].prompt == build_math_prompt("p1")
    assert len(build_dev_examples(dev_file, limit=2)) == 2
