from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..calibration.dataset import CalibrationDataset
from ..compression.utils import ProjectSettings, get_logger
from .checkpoint import (
    delete_recovery_checkpoint,
    load_recovery_checkpoint,
    recovery_checkpoint_exists,
    save_recovery_checkpoint,
)

LOGGER = get_logger('recovery.sparse_finetuning')

class TextDataset(Dataset[str]):
    def __init__(self, samples: tuple[str, ...]) -> None:
        self._samples: tuple[str, ...] = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> str:
        return self._samples[index]

def _build_dataloader(
    dataset: CalibrationDataset,
    settings: ProjectSettings,
) -> DataLoader[str]:
    """Create shuffled batches from the calibration text corpus."""
    return DataLoader(
        TextDataset(dataset.samples),
        batch_size=settings.finetune.batch_size,
        shuffle=True,
    )


def _prepare_batch(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Tokenize raw text and prepare causal language-model inputs."""
    batch = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    batch = {k: v.to(device) for k, v in batch.items()}
    batch["labels"] = batch["input_ids"].clone()

    return batch


def _apply_gradient_masks(
    model: torch.nn.Module,
    masks: dict[str, torch.Tensor],
) -> None:
    """Prevent optimizer updates to pruned weights."""
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue

        mask = masks.get(name)
        if mask is None:
            continue

        parameter.grad.mul_(mask)


@torch.no_grad()
def _apply_weight_masks(
    model: torch.nn.Module,
    masks: dict[str, torch.Tensor],
) -> None:
    for name, parameter in model.named_parameters():
        mask = masks.get(name)
        if mask is None:
            continue

        parameter.mul_(mask)

@torch.inference_mode()
def _verify_masks(
    model: torch.nn.Module,
    masks: dict[str, torch.Tensor],
) -> None:
    for name, parameter in model.named_parameters():
        mask = masks.get(name)
        if mask is None:
            continue

        if mask.device != parameter.device:
            mask = mask.to(parameter.device)

        assert torch.allclose(
            parameter[mask == 0],
            torch.zeros_like(parameter[mask == 0]),
        )


def _build_optimizer(
    model: torch.nn.Module,
    settings: ProjectSettings,
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=settings.finetune.learning_rate,
        weight_decay=settings.finetune.weight_decay,
    )

def sparse_finetune(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: CalibrationDataset,
    masks: dict[str, torch.Tensor],
    settings: ProjectSettings,
) -> None:
    """Recover accuracy after pruning while preserving sparsity."""

    device = next(model.parameters()).device
    masks = {
        name: mask.to(device)
        for name, mask in masks.items()
    }
    was_training = model.training
    model.train()

    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    dataloader = _build_dataloader(dataset, settings)
    optimizer = _build_optimizer(model, settings)

    num_trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    LOGGER.info("Trainable parameters: %d", num_trainable)

    start_epoch = 0

    if recovery_checkpoint_exists(settings):
        LOGGER.info("Loading sparse fine-tuning checkpoint")

        start_epoch = load_recovery_checkpoint(
            model=model,
            optimizer=optimizer,
            settings=settings,
        )

        LOGGER.info(
            "Resuming sparse fine-tuning from epoch %d",
            start_epoch + 1,
        )

    try:
        for epoch in range(start_epoch, settings.finetune.epochs):
            epoch_loss = 0.0
            num_batches = 0

            for batch_texts in dataloader:
                batch = _prepare_batch(
                    texts=batch_texts,
                    tokenizer=tokenizer,
                    max_length=settings.calibration.max_length,
                    device=device,
                )

                optimizer.zero_grad(set_to_none=True)
                loss = model(**batch).loss
                epoch_loss += loss.item()
                num_batches += 1
                loss.backward()

                _apply_gradient_masks(model, masks)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    settings.finetune.max_grad_norm,
                )

                optimizer.step()

                del loss
                del batch

                _apply_weight_masks(model, masks)
                torch.cuda.empty_cache()

                if __debug__:
                    _verify_masks(model, masks)

            LOGGER.info(
                "Epoch %d | loss %.4f",
                epoch + 1,
                epoch_loss / num_batches,
            )

            save_recovery_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch + 1,
                settings=settings,
            )

            if epoch % 5 == 0:
                LOGGER.info(
                    "allocated %.2f GB | reserved %.2f GB",
                    torch.cuda.memory_allocated() / 1024**3,
                    torch.cuda.memory_reserved() / 1024**3,
                )

        delete_recovery_checkpoint(settings)

        LOGGER.info(
            "Sparse fine-tuning complete after %d epochs",
            settings.finetune.epochs,
        )

    finally:
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.train(was_training)


