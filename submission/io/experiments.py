from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..compression.utils import ProjectSettings, get_logger

LOGGER = get_logger("io.experiments")


CSV_COLUMNS = (
    "timestamp",
    "run_id",
    "model",
    "algorithm",
    "requested_sparsity",
    "achieved_sparsity",
    "recovery",
    "epochs",
    "learning_rate",
    "weight_decay",
    "batch_size",
    "calibration_dataset",
    "calibration_samples",
    "compression_time_s",
    "finetune_time_s",
    "checkpoint_size_bytes",
    "accuracy",
    "parse_rate",
)


def append_experiment(
    metadata: dict[str, Any],
    settings: ProjectSettings,
) -> None:
    """
    Append one experiment to experiments/runs.csv.
    """

    csv_path = settings.project_root / "experiments" / "runs.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not csv_path.exists()

    evaluation = metadata.get("evaluation", {})
    runtime = metadata.get("runtime_seconds", {})
    calibration = metadata.get("calibration", {})
    compression = metadata.get("compression_parameters", {})
    sparsity = metadata.get("sparsity", {})

    row = {
        "timestamp": metadata.get("timestamp"),
        "run_id": metadata.get("run_id"),
        "model": metadata.get("base_model"),
        "algorithm": metadata.get("compression_method"),
        "requested_sparsity": compression.get("sparsity"),
        "achieved_sparsity": sparsity.get("achieved"),
        "recovery": settings.finetune.enabled,
        "epochs": settings.finetune.epochs,
        "learning_rate": settings.finetune.learning_rate,
        "weight_decay": settings.finetune.weight_decay,
        "batch_size": settings.finetune.batch_size,
        "calibration_dataset": calibration.get("dataset"),
        "calibration_samples": calibration.get("requested_samples"),
        "compression_time_s": runtime.get("compression_recipe"),
        "finetune_time_s": runtime.get("sparse_finetuning"),
        "checkpoint_size_bytes": metadata.get("checkpoint_size_bytes"),
        "accuracy": evaluation.get("accuracy"),
        "parse_rate": evaluation.get("parse_rate"),
    }

    with csv_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS,
        )

        if write_header:
            writer.writeheader()

        writer.writerow(row)

    LOGGER.info(
        "Appended experiment to %s",
        csv_path,
    )