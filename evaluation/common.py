"""Shared utilities for instruction-model evaluation."""

from __future__ import annotations

import json
import logging
import re
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

try:
    from .cache_env import configure_hf_cache
except ImportError:
    from cache_env import configure_hf_cache

configure_hf_cache()

from tqdm.auto import tqdm

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*register_constant.*Enum subclasses.*",
)

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

BOXED_INSTRUCTION = (
    "Answer the following multiple-choice question. Reason carefully, but keep "
    "the reasoning concise. After reasoning, output the final answer on its own "
    "last line using exactly this format: \\boxed{{X}} where X is one of "
    "({letters}). Do not write anything after that line. Example last line: "
    "\\boxed{{A}}."
)

BOXED_RE = re.compile(r"\\boxed\s*\{\s*([A-Za-z])\s*\}")
STRICT_ANSWER_LINE_RE = re.compile(
    r"^\s*(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-Za-z])\)?\s*\.?\s*$",
    re.IGNORECASE,
)
LETTER_ONLY_RE = re.compile(r"^\s*\(?([A-Za-z])\)?\s*$")


def configure_logging(verbose: bool = False) -> None:
    """Silence library logs by default; enable with --verbose."""
    if verbose:
        level = logging.INFO
    else:
        level = logging.ERROR
        warnings.filterwarnings("ignore")

    logging.basicConfig(level=level)
    for name in (
        "transformers",
        "datasets",
        "huggingface_hub",
        "httpx",
        "httpcore",
        "torch",
        "accelerate",
    ):
        logging.getLogger(name).setLevel(level)

    try:
        from transformers.utils import logging as transformers_logging

        if verbose:
            transformers_logging.set_verbosity_info()
            transformers_logging.enable_progress_bar()
        else:
            transformers_logging.set_verbosity_error()
            transformers_logging.disable_progress_bar()
    except Exception:
        pass

    try:
        from datasets.utils import logging as datasets_logging

        if verbose:
            datasets_logging.set_verbosity_info()
            datasets_logging.enable_progress_bar()
        else:
            datasets_logging.set_verbosity_error()
            datasets_logging.disable_progress_bar()
    except Exception:
        pass


@dataclass
class EvalExample:
    example_id: str
    prompt: str
    gold: str
    metadata: dict[str, Any]


@dataclass
class EvalPrediction:
    example_id: str
    gold: str
    prediction: str | None
    correct: bool
    response: str
    metadata: dict[str, Any]


class ResponseGenerator(Protocol):
    def generate_responses(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        batch_size: int = 4,
        show_progress: bool = True,
        desc: str = "Generating",
    ) -> list[str]:
        ...


def format_choices(choices: Sequence[str]) -> str:
    lines = []
    for i, choice in enumerate(choices):
        letter = chr(ord("A") + i)
        lines.append(f"{letter}. {choice.strip()}")
    return "\n".join(lines)


def build_mcq_prompt(question: str, choices: Sequence[str]) -> str:
    letters = ", ".join(chr(ord("A") + i) for i in range(len(choices)))
    return (
        f"{BOXED_INSTRUCTION.format(letters=letters)}\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Choices:\n{format_choices(choices)}\n"
    )


def extract_boxed_letter(text: str, valid_letters: Sequence[str] | None = None) -> str | None:
    """Extract the choice letter from a model response, preferring \\boxed{}."""

    def _valid(letter: str) -> str | None:
        letter = letter.upper()
        if valid_letters is None or letter in valid_letters:
            return letter
        return None

    matches = BOXED_RE.findall(text)
    if matches:
        letter = _valid(matches[-1])
        if letter is not None:
            return letter

    # Only inspect the last few lines so mid-reasoning phrases are ignored.
    tail_lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()][-5:]
    for line in reversed(tail_lines):
        boxed = BOXED_RE.search(line)
        if boxed:
            letter = _valid(boxed.group(1))
            if letter is not None:
                return letter
        m = STRICT_ANSWER_LINE_RE.match(line)
        if m:
            letter = _valid(m.group(1))
            if letter is not None:
                return letter
        m = LETTER_ONLY_RE.match(line)
        if m:
            letter = _valid(m.group(1))
            if letter is not None:
                return letter
    return None


def load_model_and_tokenizer(
    model_name: str = DEFAULT_MODEL,
    dtype: str = "bfloat16",
    device_map: str = "auto",
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def generate_responses(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int = 4096,
    temperature: float = 0.0,
    batch_size: int = 4,
    show_progress: bool = True,
    desc: str = "Generating",
) -> list[str]:
    backend_generate = getattr(model, "generate_responses", None)
    if callable(backend_generate):
        return backend_generate(
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            batch_size=batch_size,
            show_progress=show_progress,
            desc=desc,
        )

    import torch

    responses: list[str] = []
    do_sample = temperature > 0
    pbar = tqdm(total=len(prompts), desc=desc, unit="ex", disable=not show_progress)

    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = prompts[start : start + batch_size]
                chat_texts = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for prompt in batch_prompts
                ]
                inputs = tokenizer(
                    chat_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                    "do_sample": do_sample,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature

                outputs = model.generate(**inputs, **gen_kwargs)
                prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()
                for i, output in enumerate(outputs):
                    generated = output[int(prompt_lens[i]) :]
                    text = tokenizer.decode(generated, skip_special_tokens=True)
                    responses.append(text)
                pbar.update(len(batch_prompts))
    finally:
        pbar.close()

    return responses

def load_prediction_checkpoint(
    checkpoint_path: str | Path,
) -> dict[str, EvalPrediction]:
    path = Path(checkpoint_path)

    if not path.is_file():
        return {}

    predictions: dict[str, EvalPrediction] = {}

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            payload = json.loads(line)
            prediction = EvalPrediction(**payload)
            predictions[prediction.example_id] = prediction

    return predictions


def append_prediction_checkpoint(
    checkpoint_path: str | Path,
    predictions: Sequence[EvalPrediction],
) -> None:
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        for prediction in predictions:
            file.write(
                json.dumps(
                    asdict(prediction),
                    ensure_ascii=False,
                )
            )
            file.write("\n")

        file.flush()


def run_multiple_choice_eval(
    examples: Sequence[EvalExample],
    model: Any,
    tokenizer: Any,
    *,
    max_new_tokens: int = 4096,
    temperature: float = 0.0,
    batch_size: int = 4,
    valid_letters: Sequence[str] | None = None,
    desc: str = "Evaluating",
    checkpoint_path: str | Path | None = None,
) -> list[EvalPrediction]:
    completed: dict[str, EvalPrediction] = {}

    if checkpoint_path is not None:
        completed = load_prediction_checkpoint(checkpoint_path)

    pending = [
        example
        for example in examples
        if example.example_id not in completed
    ]

    predictions_by_id = dict(completed)

    pbar = tqdm(
        total=len(examples),
        initial=len(completed),
        desc=desc,
        unit="ex",
    )

    try:
        dispatch_batch_size = batch_size
        backend_batch_size = getattr(model, "dispatch_batch_size", None)
        if callable(backend_batch_size):
            dispatch_batch_size = backend_batch_size(batch_size)

        continuous_dispatch = bool(
            getattr(model, "supports_continuous_dispatch", False)
        )
        starts = (
            [0]
            if continuous_dispatch and pending
            else range(0, len(pending), dispatch_batch_size)
        )
        for start in starts:
            batch_examples = pending[start : start + dispatch_batch_size]
            if continuous_dispatch:
                batch_examples = pending
            batch_prompts = [
                example.prompt
                for example in batch_examples
            ]

            responses = generate_responses(
                model,
                tokenizer,
                batch_prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                batch_size=len(batch_prompts),
                show_progress=False,
                desc=f"{desc} batch",
            )

            batch_predictions: list[EvalPrediction] = []

            for example, response in zip(batch_examples, responses):
                letters = valid_letters

                if letters is None:
                    n_choices = example.metadata.get("num_choices")

                    if n_choices is not None:
                        letters = [
                            chr(ord("A") + i)
                            for i in range(int(n_choices))
                        ]

                prediction = extract_boxed_letter(
                    response,
                    letters,
                )

                result = EvalPrediction(
                    example_id=example.example_id,
                    gold=example.gold,
                    prediction=prediction,
                    correct=(
                        prediction is not None
                        and prediction.upper() == example.gold.upper()
                    ),
                    response=response,
                    metadata=example.metadata,
                )

                batch_predictions.append(result)
                predictions_by_id[example.example_id] = result

            if checkpoint_path is not None:
                append_prediction_checkpoint(
                    checkpoint_path,
                    batch_predictions,
                )

            pbar.update(len(batch_examples))

    finally:
        pbar.close()

    return [
        predictions_by_id[example.example_id]
        for example in examples
        if example.example_id in predictions_by_id
    ]


def summarize_predictions(predictions: Iterable[EvalPrediction]) -> dict[str, Any]:
    preds = list(predictions)
    n = len(preds)
    n_correct = sum(1 for p in preds if p.correct)
    n_parsed = sum(1 for p in preds if p.prediction is not None)
    return {
        "num_examples": n,
        "num_correct": n_correct,
        "accuracy": (n_correct / n) if n else 0.0,
        "num_parsed": n_parsed,
        "parse_rate": (n_parsed / n) if n else 0.0,
    }


def save_results(
    output_path: str | Path,
    *,
    benchmark: str,
    model_name: str,
    summary: dict[str, Any],
    predictions: Sequence[EvalPrediction],
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": benchmark,
        "model_name": model_name,
        "summary": summary,
        "extra": extra or {},
        "predictions": [asdict(p) for p in predictions],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Wrote results to {path}")
