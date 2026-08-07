from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*register_constant.*Enum subclasses.*",
)

def response_checkpoint_path(
    output_directory: str | Path,
) -> Path:
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "responses.jsonl"


def load_completed_ids(
    output_directory: str | Path,
) -> set[str]:
    path = response_checkpoint_path(output_directory)

    if not path.exists():
        return set()

    completed: set[str] = set()

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                completed.add(json.loads(line)["id"])

    return completed


def append_response(
    output_directory: str | Path,
    response: dict[str, Any],
) -> None:
    path = response_checkpoint_path(output_directory)

    with path.open("a", encoding="utf-8") as file:
        json.dump(response, file)
        file.write("\n")
        file.flush()


def delete_response_checkpoint(
    output_directory: str | Path,
) -> None:
    path = response_checkpoint_path(output_directory)

    if path.exists():
        path.unlink()