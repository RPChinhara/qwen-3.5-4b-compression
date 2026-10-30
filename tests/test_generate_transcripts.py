from __future__ import annotations

import json

import pytest

from evaluation.generate_transcripts import (
    _is_contest_problem,
    _problem_key,
    check_run_settings,
    keep_attempt,
    load_attempts,
    run_attempt,
    shortest_attempts,
)


CONTEST_ROW = {
    "problem": "Find x.",
    "answer": "5",
    "question_type": "math-word-problem",
    "problem_is_valid": "Yes",
    "solution_is_valid": "Yes",
    "source": "olympiads",
    "synthetic": False,
}


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"source": "orca_math"}, False),
        ({"synthetic": True}, False),
        ({"question_type": "proof"}, False),
        ({"question_type": "MCQ"}, False),
        ({"answer": "proof"}, False),
        ({"answer": None}, False),
        ({"answer": "x" * 41}, False),
        ({"solution_is_valid": "No"}, False),
    ],
)
def test_contest_filter(change: dict, expected: bool) -> None:
    assert _is_contest_problem({**CONTEST_ROW, **change}) is expected


@pytest.mark.parametrize(
    ("response", "tokens", "expected"),
    [
        ("think\n</think>\n\nSo \\boxed{5}", 10, True),
        ("think\n</think>\n\nSo $\\boxed{5}$.", 10, True),
        ("think\n</think>\n\nSo \\boxed{6}", 10, False),
        ("no reasoning close \\boxed{5}", 10, False),
        ("\\boxed{5}\n</think>\n\nI am not sure.", 10, False),
        ("think\n</think>\n\n\\boxed{5} and then a long tail", 10, False),
        ("think\n</think>\n\nSo \\boxed{5}", 100, False),
    ],
)
def test_keep_attempt(response: str, tokens: int, expected: bool) -> None:
    assert keep_attempt(response, "5", tokens, max_new_tokens=100) is expected


def test_shortest_correct_attempt_wins() -> None:
    tokenizer = lambda text: {"input_ids": text.split()}  # noqa: E731
    problems = [{"problem": "p", "answer": "5"}, {"problem": "q", "answer": "7"}]
    good_long = "a b c d e\n</think>\n\n\\boxed{5}"
    good_short = "a\n</think>\n\n\\boxed{5}"
    wrong = "a\n</think>\n\n\\boxed{1}"

    kept, stats = shortest_attempts(
        problems,
        [(good_long, good_short), (wrong, wrong)],
        tokenizer,
        max_new_tokens=100,
    )

    assert [row["response"] for row in kept] == [good_short]
    assert stats == {
        "attempts": 4,
        "usable_attempts": 2,
        "problems": 2,
        "problems_kept": 1,
    }


class _StoppingGenerator:
    """Finishes ``limit`` responses, then dies as a killed run would."""

    def __init__(self, limit: int | None = None) -> None:
        self.limit = limit
        self.prompts: list[str] = []

    def generate_responses(self, prompts, *, on_response, **_kwargs):
        self.prompts = list(prompts)

        for index, prompt in enumerate(prompts):
            if index == self.limit:
                raise KeyboardInterrupt
            on_response(index, f"answer to {prompt[-1]}")

        return []


def _run(generator, problems, done, path, attempt=0) -> int:
    with path.open("a", encoding="utf-8") as log:
        return run_attempt(
            generator,
            problems,
            attempt,
            done,
            log,
            max_new_tokens=10,
            desc="test",
            sampling={"seed": 42},
        )


def test_stopped_pass_resumes_only_what_is_missing(tmp_path) -> None:
    path = tmp_path / "attempts.jsonl"
    problems = [{"problem": name} for name in "abcd"]

    with pytest.raises(KeyboardInterrupt):
        _run(_StoppingGenerator(limit=2), problems, {}, path)

    done = load_attempts(path)
    assert len(done) == 2

    resumed = _StoppingGenerator()
    assert _run(resumed, problems, done, path) == 2
    assert [prompt[-1] for prompt in resumed.prompts] == ["c", "d"]

    done = load_attempts(path)
    assert sorted(done.values()) == [f"answer to {name}" for name in "abcd"]

    finished = _StoppingGenerator()
    assert _run(finished, problems, done, path) == 0
    assert finished.prompts == []


def test_attempts_of_one_problem_are_tracked_separately(tmp_path) -> None:
    path = tmp_path / "attempts.jsonl"
    problems = [{"problem": "a"}]

    done: dict = {}
    assert _run(_StoppingGenerator(), problems, done, path, attempt=0) == 1
    assert _run(_StoppingGenerator(), problems, done, path, attempt=1) == 1
    assert len(load_attempts(path)) == 2


def test_load_attempts_drops_a_cut_off_final_line(tmp_path) -> None:
    path = tmp_path / "attempts.jsonl"
    good = json.dumps({"key": "k", "attempt": 0, "response": "r"}) + "\n"
    path.write_text(good + '{"key": "other", "resp')

    assert load_attempts(path) == {("k", 0): "r"}
    assert path.read_text() == good


def test_load_attempts_handles_a_new_run(tmp_path) -> None:
    assert load_attempts(tmp_path / "attempts.jsonl") == {}


def test_run_settings_must_match_on_resume(tmp_path) -> None:
    path = tmp_path / "run.json"

    check_run_settings(path, {"seed": 42})
    check_run_settings(path, {"seed": 42})

    with pytest.raises(ValueError, match="new --output-dir"):
        check_run_settings(path, {"seed": 43})


def test_problem_key_is_stable() -> None:
    assert _problem_key({"problem": "a"}) == _problem_key({"problem": "a", "answer": "1"})
