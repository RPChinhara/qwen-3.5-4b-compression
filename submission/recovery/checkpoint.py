from __future__ import annotations

from pathlib import Path

import torch

from ..compression.utils import ProjectSettings, get_logger

LOGGER = get_logger("recovery.checkpoint")

CHECKPOINT_VERSION = 1


def recovery_checkpoint_path(
    settings: ProjectSettings,
) -> Path:
    directory = settings.project_root / "models" / "temp"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / "recovery.pt"


def recovery_checkpoint_exists(
    settings: ProjectSettings,
) -> bool:
    return recovery_checkpoint_path(settings).is_file()


def _fingerprint(
    settings: ProjectSettings,
) -> dict[str, object]:
    return {
        "model": settings.model.base_model,
        "sparsity": settings.magnitude.sparsity,
        # "epochs": settings.finetune.epochs,
        "learning_rate": settings.finetune.learning_rate,
        "weight_decay": settings.finetune.weight_decay,
        "batch_size": settings.finetune.batch_size,
        "dataset": settings.calibration.dataset,
        "max_length": settings.calibration.max_length,
    }


def save_recovery_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    settings: ProjectSettings,
) -> None:
    path = recovery_checkpoint_path(settings)
    temporary_path = path.with_suffix(".tmp")

    checkpoint = {
        "version": CHECKPOINT_VERSION,
        "fingerprint": _fingerprint(settings),
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)

    LOGGER.info(
        "Saved sparse fine-tuning checkpoint after epoch %d",
        epoch,
    )


def load_recovery_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    settings: ProjectSettings,
) -> int:
    path = recovery_checkpoint_path(settings)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    version = checkpoint.get("version")
    if version != CHECKPOINT_VERSION:
        raise RuntimeError(
            f"Unsupported recovery checkpoint version: {version}"
        )

    checkpoint_fingerprint = checkpoint.get("fingerprint")
    current_fingerprint = _fingerprint(settings)

    if checkpoint_fingerprint != current_fingerprint:
        LOGGER.warning(
            "Recovery checkpoint belongs to a different experiment. "
            "Discarding checkpoint and restarting fine-tuning."
        )

        path.unlink(missing_ok=True)
        return 0

    model.load_state_dict(checkpoint["model"])

    try:
        optimizer.load_state_dict(checkpoint["optimizer"])
    except ValueError:
        LOGGER.warning(
            "Optimizer state is incompatible with the recovery checkpoint. "
            "Continuing with a freshly initialized optimizer."
        )

    torch.set_rng_state(checkpoint["torch_rng"])

    if torch.cuda.is_available() and "cuda_rng" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    LOGGER.info(
        "Loaded sparse fine-tuning checkpoint from epoch %d",
        checkpoint["epoch"],
    )

    return int(checkpoint["epoch"])


def delete_recovery_checkpoint(
    settings: ProjectSettings,
) -> None:
    path = recovery_checkpoint_path(settings)

    if path.exists():
        path.unlink()

        LOGGER.info(
            "Deleted sparse fine-tuning recovery checkpoint."
        )