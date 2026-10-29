"""LoRA transfer-learning recovery of NuminaMath-1.5."""

from __future__ import annotations

from collections.abc import Sequence
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import random
import threading
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import (
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.modeling_layers import GradientCheckpointingLayer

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

# Training sample: 100k examples drawn from the seed-42 shuffled valid set.
TARGET_SAMPLES = 100_000
SEED = 42


# Cap on padded tokens (rows x longest row) in one validation batch; bounds
# the bf16 logits tensor (248k vocab) at roughly 8 GB.
VAL_MAX_BATCH_TOKENS = 16_384

# Batches per length-sorted megabatch when grouping training batches.
MEGABATCH_BATCHES = 64


class TokenizedDataset(Dataset[np.ndarray]):
    """Pre-tokenized, truncated samples; tokenizing once avoids per-step work."""

    def __init__(self, token_ids: Sequence[np.ndarray]) -> None:
        self.token_ids = token_ids
        self.lengths = np.fromiter(
            (len(ids) for ids in token_ids),
            dtype=np.int64,
            count=len(token_ids),
        )

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.token_ids[index]


def _tokenize_samples(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    chunk_size: int = 1024,
) -> list[np.ndarray]:

    token_ids: list[np.ndarray] = []

    for start in range(0, len(texts), chunk_size):
        encoded = tokenizer(
            list(texts[start:start + chunk_size]),
            truncation=True,
            max_length=max_length,
        )

        token_ids.extend(
            np.asarray(ids, dtype=np.int32)
            for ids in encoded["input_ids"]
        )

    return token_ids


class PaddingCollator:
    """Pad token-id arrays into a causal-LM batch (CPU tensors)."""

    def __init__(self, pad_token_id: int, padding_side: str) -> None:
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side

    def __call__(
        self,
        items: Sequence[np.ndarray],
    ) -> dict[str, torch.Tensor]:

        width = max(len(ids) for ids in items)

        input_ids = np.full(
            (len(items), width),
            self.pad_token_id,
            dtype=np.int64,
        )
        attention_mask = np.zeros(
            (len(items), width),
            dtype=np.int64,
        )

        for row, ids in enumerate(items):
            if self.padding_side == "left":
                span = slice(width - len(ids), width)
            else:
                span = slice(0, len(ids))

            input_ids[row, span] = ids
            attention_mask[row, span] = 1

        input_ids_tensor = torch.from_numpy(input_ids)
        attention_mask_tensor = torch.from_numpy(attention_mask)

        return {
            "input_ids": input_ids_tensor,
            "attention_mask": attention_mask_tensor,
            # Causal-LM labels, with padding ignored in the loss.
            "labels": input_ids_tensor.masked_fill(
                attention_mask_tensor == 0,
                IGNORE_INDEX,
            ),
        }


def _input_device(model: torch.nn.Module) -> torch.device:
    embedding = model.get_input_embeddings()

    if embedding is None or not hasattr(embedding, "weight"):
        raise ValueError("Model does not expose input embeddings")

    return embedding.weight.device


def _to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:

    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
    }


class LengthGroupedBatchSampler(Sampler[list[int]]):
    """
    Batches of exactly ``batch_size`` samples with similar lengths.

    Each epoch: a seeded random permutation is cut into megabatches, each
    megabatch is sorted by length and sliced into batches, and the batch
    order is shuffled.  Steps per epoch and samples per step match plain
    shuffling, and the order depends only on ``seed + epoch``, so resuming
    from a checkpoint reproduces it.
    """

    def __init__(
        self,
        lengths: np.ndarray,
        batch_size: int,
        seed: int,
        megabatch_batches: int = MEGABATCH_BATCHES,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.megabatch_batches = megabatch_batches
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return -(-len(self.lengths) // self.batch_size)

    def _batches(self) -> list[list[int]]:

        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(
            len(self.lengths),
            generator=generator,
        ).numpy()

        megabatch_size = self.batch_size * self.megabatch_batches
        batches: list[list[int]] = []

        for start in range(0, len(order), megabatch_size):
            chunk = order[start:start + megabatch_size]
            chunk = chunk[np.argsort(-self.lengths[chunk], kind="stable")]

            batches.extend(
                chunk[i:i + self.batch_size].tolist()
                for i in range(0, len(chunk), self.batch_size)
            )

        shuffled = torch.randperm(
            len(batches),
            generator=generator,
        ).tolist()

        return [batches[i] for i in shuffled]

    def __iter__(self):
        return iter(self._batches())

    def padding_efficiency(self) -> float:
        """Real tokens / padded tokens for the current epoch's batches."""

        padded = sum(
            int(self.lengths[batch].max()) * len(batch)
            for batch in self._batches()
        )

        return float(self.lengths.sum()) / padded


def _build_dataloader(
    dataset: TokenizedDataset,
    batch_size: int,
    collate: PaddingCollator,
    sampler: LengthGroupedBatchSampler | None,
) -> DataLoader:

    common = {
        "collate_fn": collate,
        "pin_memory": torch.cuda.is_available(),
    }

    if sampler is not None:
        return DataLoader(dataset, batch_sampler=sampler, **common)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        **common,
    )


def _repair_triton_autotuners() -> int:
    """
    Backfill the state gptqmodel's Triton autotuner patch expects.

    ``import gptqmodel`` replaces ``Autotuner.run`` with a thread-safe
    version that reads ``_cache``, ``_cache_lock`` and ``_cache_futures``,
    which only its patched ``__init__`` creates.  The fla kernels used by
    the Qwen3.5 linear-attention layers build their autotuners when the
    model code is imported, so if gptqmodel is imported afterwards (peft
    does so) every fla kernel call fails with a missing ``_cache_lock``.
    Importing gptqmodel here applies the patch regardless of import order,
    and the loop repairs autotuners that were built before it.

    Returns the number of autotuners repaired.
    """

    try:
        import gptqmodel  # noqa: F401  (applies the Triton patch)
        from triton.runtime.autotuner import Autotuner
    except ImportError:
        return 0

    if not getattr(Autotuner, "_gptqmodel_threadsafe", False):
        return 0

    repaired = 0

    # Scanning every live object touches deprecated aliases that warn.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for obj in gc.get_objects():
            if isinstance(obj, Autotuner) and not hasattr(obj, "_cache_lock"):
                obj._cache = dict(getattr(obj, "cache", {}))
                obj.cache = obj._cache
                obj._cache_lock = threading.RLock()
                obj._cache_futures = {}
                repaired += 1

    return repaired


def _make_optimizer(
    parameters: list[torch.nn.Parameter],
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.AdamW:

    return torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
        fused=all(parameter.is_cuda for parameter in parameters),
    )


def _enable_fused_state(optimizer: torch.optim.Optimizer) -> None:
    """
    Make a loaded optimizer state usable by the fused AdamW kernel.

    ``load_state_dict`` copies the saved param-group options, so a
    checkpoint written by the non-fused optimizer would silently turn
    ``fused`` off, and its ``step`` counters are CPU tensors.
    """

    if not optimizer.defaults.get("fused"):
        return

    for group in optimizer.param_groups:
        group["fused"] = True

        for parameter in group["params"]:
            state = optimizer.state.get(parameter)

            if state and "step" in state:
                state["step"] = state["step"].to(
                    device=parameter.device,
                    dtype=torch.float32,
                )


def _configure_gradient_checkpointing(
    model: PreTrainedModel,
    checkpoint_layers: int,
) -> tuple[int, int]:
    """
    Checkpoint the first ``checkpoint_layers`` decoder layers.

    -1 checkpoints every layer and 0 none.  Returns (checkpointed, total).
    """

    layers = [
        module
        for module in model.modules()
        if isinstance(module, GradientCheckpointingLayer)
        and "DecoderLayer" in type(module).__name__
    ]

    count = (
        len(layers)
        if checkpoint_layers < 0
        else min(checkpoint_layers, len(layers))
    )

    if count == 0:
        return 0, len(layers)

    model.gradient_checkpointing_enable()

    # Required so checkpointed layers receive gradients through frozen
    # embeddings.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    for layer in layers[count:]:
        layer.gradient_checkpointing = False

    return count, len(layers)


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
    best_val_loss: float,
    best_epoch: int,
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
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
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
    max_patience: int,
) -> tuple[int, float, int, int]:
    """
    Load a LoRA checkpoint.

    Returns:
        start_epoch,
        best_val_loss,
        best_epoch,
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

    if "best_val_loss" not in checkpoint:
        raise ValueError(
            f"{path} was written by the old train-loss early stopping "
            "and has no best_val_loss. Delete "
            f"{LORA_CHECKPOINT_DIR} to start a fresh validation-based run."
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

    _enable_fused_state(optimizer)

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
    best_val_loss = float(checkpoint["best_val_loss"])
    best_epoch = int(checkpoint.get("best_epoch", 0))
    patience_counter = int(
        checkpoint["patience_counter"]
    )

    LOGGER.info(
        "Loaded LoRA checkpoint from epoch %d | "
        "best val loss %.6f (epoch %d) | patience %d/%d",
        epoch,
        best_val_loss,
        best_epoch,
        patience_counter,
        max_patience,
    )

    return (
        epoch,
        best_val_loss,
        best_epoch,
        patience_counter,
    )


# ============================================================================
# Validation split
# ============================================================================

def _problem_hash(problem: object) -> str:
    """Hash of the problem text: strip + lowercase + collapse whitespace."""

    normalized = " ".join(str(problem or "").lower().split())

    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _largest_remainder_counts(
    proportions: dict[str, float],
    total: int,
) -> dict[str, int]:
    """Split ``total`` across categories so the counts sum to exactly total."""

    raw_counts = {
        category: proportion * total
        for category, proportion in proportions.items()
    }

    counts = {
        category: int(raw)
        for category, raw in raw_counts.items()
    }

    remaining = total - sum(counts.values())

    by_remainder = sorted(
        raw_counts,
        key=lambda category: (
            -(raw_counts[category] - counts[category]),
            category,
        ),
    )

    for category in by_remainder[:remaining]:
        counts[category] += 1

    return counts


def _build_validation_samples(
    *,
    full_dataset,
    train_indices: list[int],
    row_to_text,
    category_field: str,
    val_size: int,
    seed: int,
    split_file: Path,
) -> tuple[str, ...]:
    """
    Draw ``val_size`` unseen examples, stratified like the training sample.

    ``full_dataset`` is the shuffled, validity-filtered dataset the training
    sample was selected from; ``train_indices`` are the training rows in it.
    NuminaMath-1.5 has no ID column, so identity is the hash of the
    normalized problem text.  The split is saved to ``split_file`` and
    reused (with all checks re-run) when the file already exists.
    """

    if category_field not in full_dataset.column_names:
        raise ValueError(
            f"val_category_field '{category_field}' not in dataset "
            f"columns {full_dataset.column_names}"
        )

    categories = [str(c) for c in full_dataset[category_field]]
    problems = full_dataset["problem"]

    train_index_set = set(train_indices)
    train_hashes = {_problem_hash(problems[i]) for i in train_indices}

    train_category_counts = Counter(categories[i] for i in train_indices)
    train_size = len(train_indices)

    removed_train_duplicates = 0
    removed_internal_duplicates = 0

    if split_file.exists():

        with split_file.open("r", encoding="utf-8") as f:
            saved = json.load(f)

        expected = {
            "val_size": val_size,
            "val_seed": seed,
            "category_field": category_field,
            "train_size": train_size,
        }

        for key, value in expected.items():
            if saved.get(key) != value:
                raise ValueError(
                    f"{split_file} was built with {key}={saved.get(key)!r} "
                    f"but this run has {key}={value!r}. Delete the file to "
                    "rebuild the split."
                )

        val_indices = []

        for item in saved["items"]:
            index = item["index"]

            if _problem_hash(problems[index]) != item["hash"]:
                raise ValueError(
                    f"{split_file}: row {index} no longer matches its "
                    "saved hash. The dataset changed; delete the file to "
                    "rebuild the split."
                )

            val_indices.append(index)

        LOGGER.info(
            "Reusing saved validation split: %s (%d examples)",
            split_file,
            len(val_indices),
        )

    else:

        # Category quotas follow the training sample's proportions.
        proportions = {
            category: count / train_size
            for category, count in train_category_counts.items()
        }

        quotas = _largest_remainder_counts(proportions, val_size)

        # Rows outside the training sample, grouped by category.
        pool = defaultdict(list)

        for index, category in enumerate(categories):
            if index not in train_index_set:
                pool[category].append(index)

        rng = random.Random(seed)

        val_indices = []
        seen_hashes = set()

        for category in sorted(quotas):

            candidates = pool[category]
            rng.shuffle(candidates)

            picked = 0

            for index in candidates:

                if picked == quotas[category]:
                    break

                problem_hash = _problem_hash(problems[index])

                if problem_hash in train_hashes:
                    removed_train_duplicates += 1
                    continue

                if problem_hash in seen_hashes:
                    removed_internal_duplicates += 1
                    continue

                seen_hashes.add(problem_hash)
                val_indices.append(index)
                picked += 1

            if picked < quotas[category]:
                raise RuntimeError(
                    f"Category '{category}' has only {picked} usable "
                    f"candidates but its validation quota is "
                    f"{quotas[category]}"
                )

        split_file.parent.mkdir(parents=True, exist_ok=True)

        with split_file.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "val_size": val_size,
                    "val_seed": seed,
                    "category_field": category_field,
                    "train_size": train_size,
                    "items": [
                        {
                            "index": index,
                            "hash": _problem_hash(problems[index]),
                            "category": categories[index],
                        }
                        for index in val_indices
                    ],
                },
                f,
            )

        LOGGER.info(
            "Saved validation split: %s",
            split_file,
        )

    # --------------------------------------------------------------------
    # Checks and logging (run on every call, including reuse)
    # --------------------------------------------------------------------

    val_category_counts = Counter(categories[i] for i in val_indices)

    LOGGER.info(
        "Validation split by '%s': train count (proportion) | val count",
        category_field,
    )

    for category in sorted(
        train_category_counts,
        key=lambda c: -train_category_counts[c],
    ):
        LOGGER.info(
            "  %-30s: train %7d (%.2f%%) | val %5d",
            category,
            train_category_counts[category],
            100.0 * train_category_counts[category] / train_size,
            val_category_counts.get(category, 0),
        )

    val_hashes = [_problem_hash(problems[i]) for i in val_indices]

    index_overlap = len(set(val_indices) & train_index_set)
    hash_overlap = len(set(val_hashes) & train_hashes)

    LOGGER.info(
        "Validation examples: %d | overlap with train: %d by row, "
        "%d by problem hash",
        len(val_indices),
        index_overlap,
        hash_overlap,
    )

    LOGGER.info(
        "Duplicate candidates skipped: %d matching a train problem, "
        "%d repeated within validation",
        removed_train_duplicates,
        removed_internal_duplicates,
    )

    if index_overlap or hash_overlap:
        raise RuntimeError("Validation set overlaps the training sample")

    if len(val_indices) != val_size:
        raise RuntimeError(
            f"Validation set has {len(val_indices)} examples, "
            f"expected {val_size}"
        )

    return tuple(row_to_text(full_dataset[i]) for i in val_indices)


# ============================================================================
# Validation loss
# ============================================================================

def _validation_batches(
    lengths: np.ndarray,
    batch_size: int,
    max_batch_tokens: int,
) -> list[list[int]]:
    """Length-sorted batches capped by row count and padded token count."""

    batches: list[list[int]] = []
    current: list[int] = []

    for index in np.argsort(lengths, kind="stable"):

        # Ascending order: this row is the longest in the batch so far.
        width = int(lengths[index])

        if current and (
            len(current) + 1 > batch_size
            or (len(current) + 1) * width > max_batch_tokens
        ):
            batches.append(current)
            current = []

        current.append(int(index))

    if current:
        batches.append(current)

    return batches


def _compute_validation_loss(
    *,
    model: torch.nn.Module,
    val_ids: Sequence[np.ndarray],
    collate: PaddingCollator,
    batch_size: int,
    device: torch.device,
    bootstrap_resamples: int,
    seed: int,
) -> tuple[float, float, int]:
    """
    Mean per-token cross-entropy on the validation set.

    Returns:
        val_loss: total token loss / total token count (one division).
        standard_error: bootstrap SE over per-example mean losses.
        token_count: number of scored tokens.

    Examples are scored in length-sorted batches; per-example losses are
    put back in dataset order before the bootstrap.
    """

    lengths = np.fromiter(
        (len(ids) for ids in val_ids),
        dtype=np.int64,
        count=len(val_ids),
    )

    batches = _validation_batches(
        lengths,
        batch_size,
        VAL_MAX_BATCH_TOKENS,
    )

    model.eval()

    loss_sum = 0.0
    token_count = 0
    per_example = np.full(len(val_ids), np.nan)

    with torch.no_grad():

        for number, indices in enumerate(batches):

            batch = _to_device(
                collate([val_ids[i] for i in indices]),
                device,
            )

            labels = batch.pop("labels")

            logits = model(**batch).logits[:, :-1, :]
            shift_labels = labels[:, 1:].to(logits.device)

            # A row of one token has nothing to predict.
            rows = [
                row
                for row, index in enumerate(indices)
                if lengths[index] > 1
            ]

            # Losses stay on the GPU until one transfer per batch.
            if rows:
                row_losses = torch.stack([
                    F.cross_entropy(
                        logits[row].float(),
                        shift_labels[row],
                        ignore_index=IGNORE_INDEX,
                        reduction="sum",
                    )
                    for row in rows
                ]).cpu().numpy().astype(np.float64)
            else:
                row_losses = np.empty(0)

            row_indices = [indices[row] for row in rows]
            row_tokens = lengths[row_indices] - 1

            per_example[row_indices] = row_losses / row_tokens

            batch_loss_sum = float(row_losses.sum())
            batch_tokens = int(row_tokens.sum())

            loss_sum += batch_loss_sum
            token_count += batch_tokens

            if number == 0 and batch_tokens:
                # Cross-check the manual loss against the HF loss.
                del logits
                hf_loss = model(**batch, labels=labels).loss.item()

                LOGGER.info(
                    "Validation loss check (first batch): manual %.6f | "
                    "model loss %.6f",
                    batch_loss_sum / batch_tokens,
                    hf_loss,
                )

    model.train()

    val_loss = loss_sum / token_count

    rng = np.random.default_rng(seed)
    per_example = per_example[~np.isnan(per_example)]

    resampled = rng.integers(
        0,
        len(per_example),
        size=(bootstrap_resamples, len(per_example)),
    )

    standard_error = float(
        per_example[resampled].mean(axis=1).std(ddof=1)
    )

    return val_loss, standard_error, token_count


def _log_padding_sanity(batch: dict[str, torch.Tensor]) -> None:
    """Log-only check that padding is masked out of the labels."""

    labels = batch["labels"]
    attention_mask = batch["attention_mask"]

    LOGGER.info(
        "Padding sanity (first train batch): labels != -100: %d | "
        "attention_mask sum: %d | padded positions with a label: %d",
        int((labels != IGNORE_INDEX).sum()),
        int(attention_mask.sum()),
        int(((attention_mask == 0) & (labels != IGNORE_INDEX)).sum()),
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

        val_size = settings.finetune.val_size
        val_seed = settings.finetune.val_seed
        val_category_field = settings.finetune.val_category_field
        val_split_file = (
            settings.project_root / settings.finetune.val_split_file
        )
        min_delta = settings.finetune.early_stopping_min_delta
        max_patience = settings.finetune.early_stopping_patience
        bootstrap_resamples = settings.finetune.bootstrap_resamples
        val_batch_size = settings.finetune.val_batch_size
        group_by_length = settings.finetune.group_by_length
        checkpoint_layers = settings.finetune.checkpoint_layers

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

        # 5. Create the final dataset.  Keep the full shuffled dataset: the
        #    validation split is drawn from the rows not selected here.
        full_dataset = hf_dataset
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

        # ============================================================
        # Validation split (disjoint from the training sample)
        # ============================================================

        val_samples = _build_validation_samples(
            full_dataset=full_dataset,
            train_indices=selected_indices,
            row_to_text=row_to_text,
            category_field=val_category_field,
            val_size=val_size,
            seed=val_seed,
            split_file=val_split_file,
        )

        del full_dataset

        # Tokenize once up front rather than on the main thread each step.
        LOGGER.info("Tokenizing training and validation samples...")

        train_dataset = TokenizedDataset(
            _tokenize_samples(samples, tokenizer, max_length)
        )
        val_ids = _tokenize_samples(val_samples, tokenizer, max_length)

        del samples
        del val_samples

        LOGGER.info(
            "Tokenized %d train examples (%d tokens, mean %.1f, "
            "%.2f%% truncated at %d) and %d validation examples",
            len(train_dataset),
            int(train_dataset.lengths.sum()),
            float(train_dataset.lengths.mean()),
            100.0 * float((train_dataset.lengths >= max_length).mean()),
            max_length,
            len(val_ids),
        )

        collate = PaddingCollator(
            pad_token_id=tokenizer.pad_token_id,
            padding_side=tokenizer.padding_side,
        )

        batch_sampler = (
            LengthGroupedBatchSampler(
                train_dataset.lengths,
                batch_size=batch_size,
                seed=SEED,
            )
            if group_by_length
            else None
        )

        dataloader = _build_dataloader(
            train_dataset,
            batch_size=batch_size,
            collate=collate,
            sampler=batch_sampler,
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

        repaired = _repair_triton_autotuners()

        if repaired:
            LOGGER.info(
                "Repaired %d Triton autotuners for gptqmodel's patch",
                repaired,
            )

        # ============================================================
        # Optimizer
        # ============================================================

        optimizer = _make_optimizer(
            trainable_parameters,
            learning_rate,
            weight_decay,
        )

        device = _input_device(model)

        was_training = model.training
        model.train()

        checkpointed, decoder_layers = _configure_gradient_checkpointing(
            model,
            checkpoint_layers,
        )
        model.config.use_cache = False

        LOGGER.info(
            "Gradient checkpointing on %d / %d decoder layers",
            checkpointed,
            decoder_layers,
        )

        # ============================================================
        # Checkpoint / early stopping state
        # ============================================================

        start_epoch = 0
        best_val_loss = float("inf")
        best_epoch = 0
        patience_counter = 0

        if LORA_LATEST_CHECKPOINT.exists():
            (
                start_epoch,
                best_val_loss,
                best_epoch,
                patience_counter,
            ) = _load_lora_checkpoint(
                model=model,
                optimizer=optimizer,
                path=LORA_LATEST_CHECKPOINT,
                device=device,
                max_patience=max_patience,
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

                total_loss = torch.zeros((), device=device)
                num_steps = 0

                LOGGER.info(
                    "LoRA epoch %d/%d",
                    epoch + 1,
                    epochs,
                )

                if batch_sampler is not None:
                    batch_sampler.set_epoch(epoch)

                    LOGGER.info(
                        "Length-grouped batches: %.1f%% of processed "
                        "tokens are real",
                        100.0 * batch_sampler.padding_efficiency(),
                    )

                for step, cpu_batch in enumerate(dataloader):

                    batch = _to_device(cpu_batch, device)

                    if step == 0 and epoch == start_epoch:
                        _log_padding_sanity(batch)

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

                    # Accumulate on the GPU; syncing every step stalls
                    # the launch queue.
                    total_loss += loss.detach().float()

                    num_steps += 1

                    if step % 100 == 0:

                        LOGGER.info(
                            "Epoch %d | step %d/%d | loss %.4f",
                            epoch + 1,
                            step,
                            len(dataloader),
                            float(loss.detach()),
                        )

                    del outputs, loss

                # ====================================================
                # Epoch statistics
                # ====================================================

                mean_loss = (
                    float(total_loss) /
                    max(num_steps, 1)
                )

                LOGGER.info(
                    "LoRA epoch %d complete | mean train loss %.6f "
                    "(reference only)",
                    epoch + 1,
                    mean_loss,
                )

                # ====================================================
                # Validation
                # ====================================================

                val_loss, val_se, val_tokens = _compute_validation_loss(
                    model=model,
                    val_ids=val_ids,
                    collate=collate,
                    batch_size=val_batch_size,
                    device=device,
                    bootstrap_resamples=bootstrap_resamples,
                    seed=val_seed,
                )

                LOGGER.info(
                    "Epoch %d | val loss %.6f +/- %.6f (bootstrap SE, "
                    "%d resamples) | %d examples, %d tokens",
                    epoch + 1,
                    val_loss,
                    val_se,
                    bootstrap_resamples,
                    len(val_ids),
                    val_tokens,
                )

                # ====================================================
                # Checkpointing and early stopping on validation loss
                # ====================================================

                if val_loss < best_val_loss - min_delta:

                    LOGGER.info(
                        "New best val loss: %.6f (previous %.6f, "
                        "min_delta %.6f)",
                        val_loss,
                        best_val_loss,
                        min_delta,
                    )

                    best_val_loss = val_loss
                    best_epoch = epoch + 1
                    patience_counter = 0

                    _save_lora_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch + 1,
                        best_val_loss=best_val_loss,
                        best_epoch=best_epoch,
                        patience_counter=patience_counter,
                        path=LORA_BEST_CHECKPOINT,
                    )

                else:
                    patience_counter += 1

                    LOGGER.info(
                        "No val improvement over %.6f (min_delta %.6f). "
                        "Patience: %d/%d",
                        best_val_loss,
                        min_delta,
                        patience_counter,
                        max_patience,
                    )

                # ====================================================
                # Always save latest checkpoint
                # ====================================================

                _save_lora_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch + 1,
                    best_val_loss=best_val_loss,
                    best_epoch=best_epoch,
                    patience_counter=patience_counter,
                    path=LORA_LATEST_CHECKPOINT,
                )

                # ====================================================
                # Early stopping
                # ====================================================

                if patience_counter >= max_patience:

                    LOGGER.info(
                        "Early stopping triggered after epoch %d. "
                        "No val improvement for %d epochs.",
                        epoch + 1,
                        max_patience,
                    )

                    break

        finally:
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            model.train(was_training)

        LOGGER.info(
            "Training finished. Best epoch: %d | best val loss: %.6f",
            best_epoch,
            best_val_loss,
        )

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
                max_patience=max_patience,
            )

            LOGGER.info(
                "Best LoRA checkpoint restored. "
                "Best epoch: %d | val loss: %.6f",
                best_epoch,
                best_val_loss,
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
