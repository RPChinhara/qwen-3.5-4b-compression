"""LoRA transfer-learning recovery of NuminaMath-1.5."""

from __future__ import annotations

from collections.abc import Sequence
from collections import defaultdict
from pathlib import Path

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

# ============================================================================
# LoRA checkpointing / early stopping
# ============================================================================

LORA_CHECKPOINT_DIR = Path("models/temp/transfer_learning")
LORA_LATEST_CHECKPOINT = LORA_CHECKPOINT_DIR / "latest.pt"
LORA_BEST_CHECKPOINT = LORA_CHECKPOINT_DIR / "best.pt"

EARLY_STOPPING_PATIENCE = 5
MIN_DELTA = 1e-4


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
        target_modules=target_modules,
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


# ============================================================================
# Checkpoint helpers
# ============================================================================

def _save_lora_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_loss: float,
    patience_counter: int,
    path: Path,
) -> None:
    """
    Save a resumable LoRA training checkpoint.

    Store adapter tensors only.  Calling ``model.state_dict()`` on a PEFT
    model also returns its frozen base-model tensors, which turns a small
    LoRA checkpoint into a full model checkpoint.  Embeddings are not LoRA
    targets in this stage, so they are explicitly excluded as well.
    """

    from peft import get_peft_model_state_dict

    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "adapter_state_dict": get_peft_model_state_dict(
            model,
            adapter_name="default",
            save_embedding_layers=False,
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_loss": best_loss,
        "patience_counter": patience_counter,
        "torch_rng_state": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()

    torch.save(checkpoint, path)

    LOGGER.info(
        "Saved LoRA checkpoint: %s",
        path,
    )


def _load_lora_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    path: Path,
    device: torch.device,
) -> tuple[int, float, int]:
    """
    Load a LoRA checkpoint.

    Returns:
        start_epoch,
        best_loss,
        patience_counter
    """

    from peft import (
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    LOGGER.info(
        "Loading LoRA checkpoint: %s",
        path,
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if "adapter_state_dict" in checkpoint:
        adapter_state_dict = checkpoint["adapter_state_dict"]
    elif "model_state_dict" in checkpoint:
        LOGGER.warning(
            "Legacy full-model LoRA checkpoint detected at %s. "
            "Extracting its LoRA adapter weights; it will be replaced "
            "with an adapter-only checkpoint after the next completed "
            "epoch.",
            path,
        )

        adapter_state_dict = get_peft_model_state_dict(
            model,
            state_dict=checkpoint["model_state_dict"],
            adapter_name="default",
            save_embedding_layers=False,
        )
    else:
        raise ValueError(
            "LoRA checkpoint contains neither adapter_state_dict nor "
            "model_state_dict."
        )

    result = set_peft_model_state_dict(
        model,
        adapter_state_dict,
        adapter_name="default",
    )

    if result is not None and result.unexpected_keys:
        raise RuntimeError(
            f"Adapter keys did not match model: {result.unexpected_keys[:5]}"
        )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"],
    )

    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(
            checkpoint["torch_rng_state"].cpu()
        )

    if (
        torch.cuda.is_available()
        and "cuda_rng_state" in checkpoint
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_state"]
        )

    epoch = int(checkpoint["epoch"])
    best_loss = float(checkpoint["best_loss"])
    patience_counter = int(
        checkpoint["patience_counter"]
    )

    LOGGER.info(
        "Loaded LoRA checkpoint from epoch %d | "
        "best loss %.6f | patience %d/%d",
        epoch,
        best_loss,
        patience_counter,
        EARLY_STOPPING_PATIENCE,
    )

    return (
        epoch,
        best_loss,
        patience_counter,
    )


class TransferLearningStage(CompressionStage):
    """
    Train LoRA adapters on the complete NuminaMath-1.5 train split.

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

        epochs = settings.finetune.epochs
        learning_rate = settings.finetune.learning_rate
        weight_decay = settings.finetune.weight_decay
        max_grad_norm = settings.finetune.max_grad_norm

        batch_size = settings.finetune.batch_size
        max_length = settings.calibration.max_length

        LOGGER.info(
            "Starting LoRA transfer-learning recovery"
        )

        LOGGER.info(
            "Dataset: AI-MO/NuminaMath-1.5"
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
        # Complete NuminaMath-1.5 dataset
        # ============================================================

        from datasets import load_dataset

        LOGGER.info(
            "Loading complete AI-MO/NuminaMath-1.5 train split..."
        )

        hf_dataset = load_dataset(
            "AI-MO/NuminaMath-1.5",
            split="train",
        )

        # Keep only examples with valid problems AND valid solutions.
        hf_dataset = hf_dataset.filter(
            lambda x: (
                str(x["problem_is_valid"]).strip().lower() == "yes"
                and str(x["solution_is_valid"]).strip().lower() == "yes"
            )
        )

        LOGGER.info(
            "Loaded %d NuminaMath-1.5 examples after validity filtering",
            len(hf_dataset),
        )

        # ============================================================
        # Proportionate sampling from a SHUFFLED valid dataset
        # ============================================================

        TARGET_SAMPLES = 100_000
        SEED = 42

        # 1. Shuffle the complete valid dataset FIRST.
        hf_dataset = hf_dataset.shuffle(seed=SEED)

        total_examples = len(hf_dataset)

        # 2. Count examples in each problem_type.
        type_counts = {}

        for problem_type in hf_dataset["problem_type"]:
            problem_type = str(problem_type)
            type_counts[problem_type] = (
                type_counts.get(problem_type, 0) + 1
            )

        LOGGER.info(
            "Problem type distribution before sampling:"
        )

        for problem_type, count in sorted(
            type_counts.items(),
            key=lambda x: -x[1],
        ):
            proportion = count / total_examples

            LOGGER.info(
                "  %-30s: %7d (%.2f%%)",
                problem_type,
                count,
                100.0 * proportion,
            )

        # 3. Determine proportional number of samples.
        raw_counts = {
            problem_type: count / total_examples * TARGET_SAMPLES
            for problem_type, count in type_counts.items()
        }

        sample_counts = {
            problem_type: int(count)
            for problem_type, count in raw_counts.items()
        }

        # Make total exactly 100,000.
        remaining = TARGET_SAMPLES - sum(sample_counts.values())

        remainders = sorted(
            type_counts,
            key=lambda pt: raw_counts[pt] - sample_counts[pt],
            reverse=True,
        )

        for problem_type in remainders[:remaining]:
            sample_counts[problem_type] += 1

        # 4. Because hf_dataset is ALREADY shuffled, scan it in its
        #    shuffled order and take the required number from each type.
        selected_indices = []
        remaining_needed = dict(sample_counts)

        for idx, problem_type in enumerate(hf_dataset["problem_type"]):
            problem_type = str(problem_type)

            if remaining_needed.get(problem_type, 0) > 0:
                selected_indices.append(idx)
                remaining_needed[problem_type] -= 1

            if len(selected_indices) == TARGET_SAMPLES:
                break

        # 5. Create the final dataset.
        hf_dataset = hf_dataset.select(selected_indices)

        # Log final sampled distribution.
        selected_type_counts = {}

        for problem_type in hf_dataset["problem_type"]:
            problem_type = str(problem_type)
            selected_type_counts[problem_type] = (
                selected_type_counts.get(problem_type, 0) + 1
            )

        LOGGER.info(
            "Problem type distribution after sampling:"
        )

        for problem_type, count in sorted(
            selected_type_counts.items(),
            key=lambda x: -x[1],
        ):
            proportion = count / len(hf_dataset)

            LOGGER.info(
                "  %-30s: %7d (%.2f%%)",
                problem_type,
                count,
                100.0 * proportion,
            )

        LOGGER.info(
            "Final proportionate dataset: %d examples",
            len(hf_dataset),
        )
        
        LOGGER.info(
            "Loaded %d NuminaMath-1.5 training examples "
            "after filtering for valid problems and solutions",
            len(hf_dataset),
        )

        # ============================================================
        # Convert dataset rows to text
        # ============================================================

        column_names = hf_dataset.column_names

        LOGGER.info(
            "NuminaMath-1.5 columns: %s",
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
            "Prepared %d complete NuminaMath-1.5 "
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

        model.gradient_checkpointing_enable()
        model.config.use_cache = False

        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        # ============================================================
        # Checkpoint / early stopping state
        # ============================================================

        start_epoch = 0
        best_loss = float("inf")
        patience_counter = 0

        if LORA_LATEST_CHECKPOINT.exists():
            (
                start_epoch,
                best_loss,
                patience_counter,
            ) = _load_lora_checkpoint(
                model=model,
                optimizer=optimizer,
                path=LORA_LATEST_CHECKPOINT,
                device=device,
            )

            LOGGER.info(
                "Resuming LoRA training from epoch %d",
                start_epoch + 1,
            )

        else:
            LOGGER.info(
                "No LoRA checkpoint found. Starting from epoch 1."
            )

        # ============================================================
        # Training
        # ============================================================

        try:
            for epoch in range(start_epoch, epochs):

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

                # ====================================================
                # Epoch statistics
                # ====================================================

                mean_loss = (
                    total_loss /
                    max(num_steps, 1)
                )

                LOGGER.info(
                    "LoRA epoch %d complete | mean loss %.6f",
                    epoch + 1,
                    mean_loss,
                )

                # ====================================================
                # Checkpointing and early stopping
                # ====================================================

                # Capture the previous best before updating it.
                previous_best_loss = best_loss
                improvement = previous_best_loss - mean_loss

                # Save best.pt whenever the training loss reaches a
                # new minimum, even if the improvement is tiny.
                if mean_loss < previous_best_loss:

                    best_loss = mean_loss

                    LOGGER.info(
                        "New best LoRA loss: %.6f "
                        "(improvement: %.6f)",
                        best_loss,
                        improvement,
                    )

                    _save_lora_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch + 1,
                        best_loss=best_loss,
                        patience_counter=patience_counter,
                        path=LORA_BEST_CHECKPOINT,
                    )

                # Reset patience only for a meaningful improvement.
                if improvement > MIN_DELTA:
                    patience_counter = 0

                else:
                    patience_counter += 1

                    LOGGER.info(
                        "No meaningful improvement. "
                        "Patience: %d/%d",
                        patience_counter,
                        EARLY_STOPPING_PATIENCE,
                    )

                # ====================================================
                # Always save latest checkpoint
                # ====================================================

                _save_lora_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch + 1,
                    best_loss=best_loss,
                    patience_counter=patience_counter,
                    path=LORA_LATEST_CHECKPOINT,
                )

                # ====================================================
                # Early stopping
                # ====================================================

                if patience_counter >= EARLY_STOPPING_PATIENCE:

                    LOGGER.info(
                        "Early stopping triggered after epoch %d. "
                        "No meaningful improvement for %d epochs.",
                        epoch + 1,
                        EARLY_STOPPING_PATIENCE,
                    )

                    break

        finally:
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            model.train(was_training)

        # ============================================================
        # MERGE LoRA
        # ============================================================
        # This is critical.
        #
        # GPTQ must receive:
        #
        #     W_merged = W_base + scale * B @ A
        #
        # rather than a PEFT wrapper containing separate adapters.
        #
        # ============================================================

        # ============================================================
        # Restore best checkpoint before merging
        # ============================================================

        if LORA_BEST_CHECKPOINT.exists():

            LOGGER.info(
                "Restoring best LoRA checkpoint before merge..."
            )

            _load_lora_checkpoint(
                model=model,
                optimizer=optimizer,
                path=LORA_BEST_CHECKPOINT,
                device=device,
            )

            LOGGER.info(
                "Best LoRA checkpoint restored. "
                "Best loss: %.6f",
                best_loss,
            )

        else:

            LOGGER.warning(
                "No best LoRA checkpoint found. "
                "Using current model."
            )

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
