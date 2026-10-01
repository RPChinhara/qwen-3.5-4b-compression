"""
Transfer-learning of NuminaMath-CoT.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..compression.base import CompressionContext, CompressionStage
from ..compression.utils import ProjectSettings, get_logger
from ..calibration.dataset import load_calibration_dataset


LOGGER = get_logger("recovery.transfer_learning")

IGNORE_INDEX = -100


class TextDataset(Dataset[str]):
    def __init__(self, samples: tuple[str, ...]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> str:
        return self.samples[index]


def _input_device(model: torch.nn.Module) -> torch.device:
    embedding = model.get_input_embeddings()

    if embedding is None or not hasattr(embedding, "weight"):
        raise ValueError("Model does not expose input embeddings")

    return embedding.weight.device


def _prepare_batch(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:

    batch = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    # Causal-LM labels.
    batch["labels"] = batch["input_ids"].clone()

    # Padding must not contribute to loss.
    if "attention_mask" in batch:
        batch["labels"] = batch["labels"].masked_fill(
            batch["attention_mask"] == 0,
            IGNORE_INDEX,
        )

    return batch


def _get_transformer_layers(model: torch.nn.Module):
    """
    Get the transformer block list.

    Qwen3.5-4B exposes the text transformer blocks as:

        model.model.layers
    """

    if not hasattr(model, "model"):
        raise ValueError("Model does not expose model.model")

    backbone = model.model

    if not hasattr(backbone, "layers"):
        raise ValueError("Model does not expose model.model.layers")

    layers = backbone.layers

    if len(layers) == 0:
        raise ValueError("Model has no transformer layers")

    return layers


def freeze_except_last_n_layers(
    model: torch.nn.Module,
    n_layers: int = 8,
) -> None:
    """
    Freeze the entire model and unfreeze only the final n transformer blocks.
    """

    layers = _get_transformer_layers(model)

    if n_layers <= 0:
        raise ValueError("n_layers must be > 0")

    if n_layers > len(layers):
        raise ValueError(
            f"Requested {n_layers} layers, "
            f"but model only has {len(layers)} layers"
        )

    # Freeze EVERYTHING first.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    first_trainable_layer = len(layers) - n_layers

    # Unfreeze only final N blocks.
    for layer_idx in range(first_trainable_layer, len(layers)):
        for parameter in layers[layer_idx].parameters():
            parameter.requires_grad_(True)

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    LOGGER.info(
        "Transfer learning: training final %d/%d transformer layers",
        n_layers,
        len(layers),
    )

    LOGGER.info(
        "Trainable parameters: %d / %d (%.2f%%)",
        trainable,
        total,
        100.0 * trainable / total,
    )

    LOGGER.info(
        "Trainable layer range: %d-%d",
        first_trainable_layer,
        len(layers) - 1,
    )


def _build_dataloader(
    samples: tuple[str, ...],
    batch_size: int,
) -> DataLoader[str]:

    return DataLoader(
        TextDataset(samples),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )


class TransferLearningStage(CompressionStage):
    """
    Train only the last N transformer layers on NuminaMath-CoT.

    This stage is intentionally NOT SparseRecoveryStage and does not
    apply sparse masks or QAD.
    """

    def apply(self, context: CompressionContext) -> None:

        settings: ProjectSettings = context.settings
        model = context.model

        if not isinstance(model, PreTrainedModel):
            raise TypeError(
                "TransferLearningStage requires a HuggingFace PreTrainedModel"
            )

        # ---------------------------------------------------------------
        # Configuration
        # ---------------------------------------------------------------

        n_layers = 8
        epochs = 1
        learning_rate = 1e-5
        weight_decay = 0.0
        max_grad_norm = 1.0

        # Reuse the existing batch size/max length configuration.
        batch_size = settings.finetune.batch_size
        max_length = settings.calibration.max_length

        LOGGER.info("Starting transfer-learning recovery")
        LOGGER.info("Dataset: AI-MO/NuminaMath-CoT")
        LOGGER.info("Split: train")
        LOGGER.info("Using COMPLETE training dataset")
        LOGGER.info("Epochs: %d", epochs)
        LOGGER.info("Batch size: %d", batch_size)
        LOGGER.info("Max length: %d", max_length)
        LOGGER.info("Learning rate: %.2e", learning_rate)

        # ---------------------------------------------------------------
        # Freeze/unfreeze
        # ---------------------------------------------------------------

        freeze_except_last_n_layers(
            model,
            n_layers=n_layers,
        )

        trainable_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ]

        if not trainable_parameters:
            raise RuntimeError(
                "Transfer learning has no trainable parameters"
            )

        # ---------------------------------------------------------------
        # Tokenizer
        # ---------------------------------------------------------------

        tokenizer = AutoTokenizer.from_pretrained(
            settings.model.base_model,
            trust_remote_code=settings.model.trust_remote_code,
        )

        # Qwen tokenizer may not have an explicit pad token.
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ---------------------------------------------------------------
        # COMPLETE NuminaMath-CoT dataset
        # ---------------------------------------------------------------

        from datasets import load_dataset

        LOGGER.info(
            "Loading complete AI-MO/NuminaMath-CoT train split..."
        )

        hf_dataset = load_dataset(
            "AI-MO/NuminaMath-CoT",
            split="train",
        )

        LOGGER.info(
            "Loaded %d NuminaMath-CoT training examples",
            len(hf_dataset),
        )

        # ---------------------------------------------------------------
        # Determine text field
        # ---------------------------------------------------------------

        column_names = hf_dataset.column_names

        LOGGER.info(
            "NuminaMath-CoT columns: %s",
            column_names,
        )

        # Existing calibration pipeline expects text.
        # NuminaMath-CoT contains problem/solution-style records, so
        # construct a textual training example from available fields.

        def row_to_text(row: dict) -> str:

            # Prefer the existing common fields.
            if "text" in row and row["text"]:
                return str(row["text"])

            problem = row.get("problem")
            solution = row.get("solution")

            if problem is not None and solution is not None:
                return (
                    f"Problem:\n{problem}\n\n"
                    f"Solution:\n{solution}"
                )

            # Fallback for schema variations.
            parts = []

            for key, value in row.items():
                if value is not None:
                    parts.append(f"{key}:\n{value}")

            return "\n\n".join(parts)

        # Materialize text strings.
        #
        # This is the expensive part in RAM, but keeps the training loop
        # simple and deterministic.
        samples = tuple(
            row_to_text(row)
            for row in hf_dataset
        )

        del hf_dataset

        LOGGER.info(
            "Prepared %d complete NuminaMath-CoT training examples",
            len(samples),
        )

        dataloader = _build_dataloader(
            samples,
            batch_size=batch_size,
        )

        # ---------------------------------------------------------------
        # Optimizer
        # ---------------------------------------------------------------

        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        device = _input_device(model)

        was_training = model.training
        model.train()

        # ---------------------------------------------------------------
        # Training
        # ---------------------------------------------------------------

        try:

            for epoch in range(epochs):

                total_loss = 0.0
                num_steps = 0

                LOGGER.info(
                    "Transfer-learning epoch %d/%d",
                    epoch + 1,
                    epochs,
                )

                for step, texts in enumerate(dataloader):

                    batch = _prepare_batch(
                        texts=texts,
                        tokenizer=tokenizer,
                        max_length=max_length,
                        device=device,
                    )

                    optimizer.zero_grad(set_to_none=True)

                    outputs = model(**batch)

                    loss = outputs.loss

                    if loss is None:
                        raise RuntimeError(
                            "Model did not return a training loss"
                        )

                    loss.backward()

                    clip_grad_norm_(
                        trainable_parameters,
                        max_grad_norm,
                    )

                    optimizer.step()

                    total_loss += float(loss.detach())
                    num_steps += 1

                    if step % 100 == 0:
                        LOGGER.info(
                            "Epoch %d | step %d/%d | loss %.4f",
                            epoch + 1,
                            step,
                            len(dataloader),
                            float(loss.detach()),
                        )

                mean_loss = total_loss / max(num_steps, 1)

                LOGGER.info(
                    "Transfer-learning epoch %d complete | mean loss %.4f",
                    epoch + 1,
                    mean_loss,
                )

        finally:
            model.train(was_training)

            # We do NOT save a recovery checkpoint here.
            # The modified model remains in context.model and will
            # immediately proceed to GPTQ.

            optimizer.zero_grad(set_to_none=True)
            del optimizer

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        LOGGER.info(
            "Transfer-learning recovery complete"
        )