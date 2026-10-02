"""LoRA transfer-learning recovery of NuminaMath-CoT."""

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

    # Ignore padding in loss.
    if "attention_mask" in batch:
        batch["labels"] = batch["labels"].masked_fill(
            batch["attention_mask"] == 0,
            IGNORE_INDEX,
        )

    return batch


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


def _prepare_lora_model(
    model: PreTrainedModel,
) -> tuple[PreTrainedModel, list[torch.nn.Parameter]]:

    try:
        from peft import (
            LoraConfig,
            TaskType,
            get_peft_model,
        )
    except ImportError as exc:
        raise ImportError(
            "LoRA recovery requires the 'peft' package. "
            "Install it with: pip install peft or uv add peft"
        ) from exc

    # Qwen transformer projections.
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        inference_mode=False,
    )

    peft_model = get_peft_model(
        model,
        lora_config,
    )

    trainable_parameters = [
        parameter
        for parameter in peft_model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "LoRA setup produced no trainable parameters. "
            f"Check target modules: {target_modules}"
        )

    trainable = sum(
        parameter.numel()
        for parameter in peft_model.parameters()
        if parameter.requires_grad
    )

    total = sum(
        parameter.numel()
        for parameter in peft_model.parameters()
    )

    LOGGER.info(
        "LoRA trainable parameters: %d / %d (%.2f%%)",
        trainable,
        total,
        100.0 * trainable / total,
    )

    LOGGER.info(
        "LoRA target modules: %s",
        ", ".join(target_modules),
    )

    LOGGER.info(
        "LoRA configuration: rank=%d alpha=%d dropout=%.3f",
        64,
        128,
        0.05,
    )

    return peft_model, trainable_parameters


class TransferLearningStage(CompressionStage):
    """
    Train LoRA adapters on the complete NuminaMath-CoT train split.

    Public API intentionally remains:

        TransferLearningStage().apply(context)

    The trained LoRA adapters are merged into the base model before
    returning, so downstream GPTQ receives a normal Hugging Face model.
    """

    def apply(self, context: CompressionContext) -> None:

        settings: ProjectSettings = context.settings
        model = context.model

        if not isinstance(model, PreTrainedModel):
            raise TypeError(
                "TransferLearningStage requires a "
                "HuggingFace PreTrainedModel"
            )

        # ============================================================
        # Configuration
        # ============================================================

        epochs = 1
        learning_rate = 1e-5
        weight_decay = 0.0
        max_grad_norm = 1.0

        batch_size = settings.finetune.batch_size
        max_length = settings.calibration.max_length

        LOGGER.info(
            "Starting LoRA transfer-learning recovery"
        )

        LOGGER.info(
            "Dataset: AI-MO/NuminaMath-CoT"
        )

        LOGGER.info(
            "Split: train"
        )

        LOGGER.info(
            "Using COMPLETE training dataset"
        )

        LOGGER.info(
            "Epochs: %d",
            epochs,
        )

        LOGGER.info(
            "Batch size: %d",
            batch_size,
        )

        LOGGER.info(
            "Max length: %d",
            max_length,
        )

        LOGGER.info(
            "Learning rate: %.2e",
            learning_rate,
        )

        # ============================================================
        # Tokenizer
        # ============================================================

        tokenizer = AutoTokenizer.from_pretrained(
            settings.model.base_model,
            trust_remote_code=settings.model.trust_remote_code,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # ============================================================
        # Complete NuminaMath-CoT dataset
        # ============================================================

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

        # ============================================================
        # Convert dataset rows to text
        # ============================================================

        column_names = hf_dataset.column_names

        LOGGER.info(
            "NuminaMath-CoT columns: %s",
            column_names,
        )

        def row_to_text(row: dict) -> str:

            if "text" in row and row["text"]:
                return str(row["text"])

            problem = row.get("problem")
            solution = row.get("solution")

            if problem is not None and solution is not None:
                return (
                    f"Problem:\n{problem}\n\n"
                    f"Solution:\n{solution}"
                )

            parts = []

            for key, value in row.items():
                if value is not None:
                    parts.append(
                        f"{key}:\n{value}"
                    )

            return "\n\n".join(parts)

        samples = tuple(
            row_to_text(row)
            for row in hf_dataset
        )

        del hf_dataset

        LOGGER.info(
            "Prepared %d complete NuminaMath-CoT "
            "training examples",
            len(samples),
        )

        dataloader = _build_dataloader(
            samples,
            batch_size=batch_size,
        )

        # ============================================================
        # Attach LoRA
        # ============================================================

        LOGGER.info(
            "Attaching LoRA adapters..."
        )

        lora_model, trainable_parameters = (
            _prepare_lora_model(model)
        )

        # IMPORTANT:
        # Context now contains the PEFT model while training.
        context.model = lora_model
        model = lora_model

        # ============================================================
        # Optimizer
        # ============================================================

        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        device = _input_device(model)

        was_training = model.training
        model.train()

        # ============================================================
        # Training
        # ============================================================

        try:

            for epoch in range(epochs):

                total_loss = 0.0
                num_steps = 0

                LOGGER.info(
                    "LoRA epoch %d/%d",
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

                    optimizer.zero_grad(
                        set_to_none=True
                    )

                    outputs = model(
                        **batch
                    )

                    loss = outputs.loss

                    if loss is None:
                        raise RuntimeError(
                            "Model did not return "
                            "a training loss"
                        )

                    loss.backward()

                    clip_grad_norm_(
                        trainable_parameters,
                        max_grad_norm,
                    )

                    optimizer.step()

                    total_loss += float(
                        loss.detach()
                    )

                    num_steps += 1

                    if step % 100 == 0:

                        LOGGER.info(
                            "Epoch %d | step %d/%d | loss %.4f",
                            epoch + 1,
                            step,
                            len(dataloader),
                            float(loss.detach()),
                        )

                mean_loss = (
                    total_loss /
                    max(num_steps, 1)
                )

                LOGGER.info(
                    "LoRA epoch %d complete | mean loss %.4f",
                    epoch + 1,
                    mean_loss,
                )

        finally:
            model.train(was_training)

        # ============================================================
        # MERGE LoRA
        # ============================================================
        #
        # This is critical.
        #
        # GPTQ must receive:
        #
        #     W_merged = W_base + scale * B @ A
        #
        # rather than a PEFT wrapper containing separate adapters.
        #
        # ============================================================

        LOGGER.info(
            "Merging trained LoRA adapters into base model..."
        )

        if not hasattr(
            model,
            "merge_and_unload",
        ):
            raise RuntimeError(
                "PEFT model does not expose "
                "merge_and_unload(); cannot safely "
                "pass LoRA output to GPTQ."
            )

        merged_model = model.merge_and_unload()

        if not isinstance(
            merged_model,
            PreTrainedModel,
        ):
            raise TypeError(
                "Merged LoRA model is not a "
                "Hugging Face PreTrainedModel"
            )

        context.model = merged_model

        LOGGER.info(
            "LoRA successfully merged."
        )

        LOGGER.info(
            "context.model now contains the "
            "LoRA-adapted BF16 weights."
        )

        # ============================================================
        # Cleanup
        # ============================================================

        optimizer.zero_grad(
            set_to_none=True
        )

        del optimizer
        del trainable_parameters
        del model
        del lora_model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        LOGGER.info(
            "LoRA transfer-learning recovery complete"
        )