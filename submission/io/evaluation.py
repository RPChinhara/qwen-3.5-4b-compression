"""Evaluation artifact loading, persistence, and scoring."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ..compression.utils import get_logger

LOGGER = get_logger("io.evaluation")


def load_results(results_directory: str | Path) -> dict[str, dict[str, Any]]:
    """
    Load every evaluation JSON file from a results directory.

    Returns
    -------
    dict
        Mapping

            benchmark_name -> parsed JSON payload

    where benchmark_name is taken from the filename.
    """
    directory = Path(results_directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Evaluation results directory does not exist: {directory}"
        )

    results: dict[str, dict[str, Any]] = {}

    for path in sorted(directory.glob("*.json")):
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            LOGGER.warning("Ignoring malformed evaluation file: %s", path)
            continue

        results[path.stem] = payload

    LOGGER.info(
        "Loaded %d evaluation result(s).",
        len(results),
    )

    return results


def copy_results(
    source_directory: str | Path,
    destination_directory: str | Path,
) -> None:
    """
    Copy evaluation JSON files into a permanent experiment directory.
    """
    source = Path(source_directory)
    destination = Path(destination_directory)

    if not source.is_dir():
        raise FileNotFoundError(source)

    destination.mkdir(parents=True, exist_ok=True)

    copied = 0

    for result in source.glob("*.json"):
        shutil.copy2(result, destination / result.name)
        copied += 1

    LOGGER.info(
        "Copied %d evaluation file(s) to %s",
        copied,
        destination,
    )


def update_metadata(
    metadata: dict[str, Any],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Insert evaluation summaries into experiment metadata.

    Only summary statistics are stored. Full predictions remain in the
    evaluation JSON files.
    """
    evaluation: dict[str, Any] = {}

    for benchmark, payload in results.items():

        summary = payload.get("summary", {})

        evaluation[benchmark] = {
            "accuracy": summary.get("accuracy"),
            "num_examples": summary.get("num_examples"),
            "num_correct": summary.get("num_correct"),
            "parse_rate": summary.get("parse_rate"),
        }

    metadata["evaluation"] = evaluation

    return metadata


def primary_result(evaluation: dict[str, Any]) -> dict[str, Any]:
    """Return the benchmark summary that ranks a run: HMMT, else MMLU-Pro Math."""

    return evaluation.get("hmmt") or evaluation.get("mmlu_pro_math") or {}


def evaluation_score(metadata: dict[str, Any]) -> float | None:
    """
    Return a scalar score used to rank experiment runs.

    This is the accuracy of the primary benchmark.
    """

    evaluation = metadata.get("evaluation")

    if not isinstance(evaluation, dict):
        return None

    accuracy = primary_result(evaluation).get("accuracy")

    if accuracy is None:
        return None

    return float(accuracy)