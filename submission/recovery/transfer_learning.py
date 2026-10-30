"""LoRA math finetuning on the model's own correct reasoning.

``train_adapters`` trains on the transcripts from
``evaluation/generate_transcripts.py`` and saves adapter checkpoints, and
``evaluation/select_adapter.py`` picks one by solving held-out problems.
``TransferLearningStage`` merges that adapter so GPTQ receives a normal model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.modeling_layers import GradientCheckpointingLayer

from ..calibration.dataset import build_chat_prompt
from ..compression.base import CompressionContext, CompressionStage
from ..compression.gptq import repair_triton_autotuners
from ..compression.utils import ProjectSettings, get_logger


LOGGER = get_logger("recovery.transfer_learning")

SEED = 42

# The Qwen3.5 projections. out_proj and in_proj_* belong to the linear-attention
# layers, which are 24 of the 32 decoder layers.
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
LORA_RANK = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05

CHECKPOINT_PREFIX = "step-"
TRAINER_STATE_FILE = "trainer_state.pt"
TRAINING_CONFIG_FILE = "training.json"

LOG_EVERY_STEPS = 10


@dataclass(frozen=True)
class TranscriptSample:
    """One tokenized transcript; tokens from ``prompt_length`` on are trained."""

    input_ids: np.ndarray
    prompt_length: int


def load_transcripts(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def tokenize_transcript(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    instruction: str,
) -> TranscriptSample:
    """Render a transcript exactly as the evaluator prompts for it."""

    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": build_chat_prompt(instruction, row["problem"]),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

    prompt_ids = tokenizer(prompt)["input_ids"]
    completion_ids = tokenizer(
        row["response"].strip() + tokenizer.eos_token
    )["input_ids"]

    return TranscriptSample(
        input_ids=np.asarray(prompt_ids + completion_ids, dtype=np.int64),
        prompt_length=len(prompt_ids),
    )


def build_samples(
    rows: Sequence[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    instruction: str,
    max_length: int,
) -> list[TranscriptSample]:
    """Tokenize transcripts, skipping long ones: truncating loses the stop tokens."""

    samples = [
        tokenize_transcript(row, tokenizer, instruction)
        for row in rows
    ]

    kept = [
        sample
        for sample in samples
        if len(sample.input_ids) <= max_length
    ]

    LOGGER.info(
        "Training on %d of %d transcripts (%d longer than %d tokens skipped)",
        len(kept),
        len(samples),
        len(samples) - len(kept),
        max_length,
    )

    if not kept:
        raise ValueError(f"No transcript fits in {max_length} tokens")

    return kept


def epoch_order(count: int, epoch: int) -> list[int]:
    """Sample order for an epoch; it depends only on the epoch, so resumes match."""

    generator = torch.Generator().manual_seed(SEED + epoch)
    return torch.randperm(count, generator=generator).tolist()


def select_loss_positions(
    sample: TranscriptSample,
    limit: int,
    stop_token_ids: Sequence[int],
    seed: int,
) -> np.ndarray:
    """
    Sequence positions whose next token is scored, sorted and at most ``limit``.

    The 248k-entry logits make scoring every token of a long transcript
    impossible, so a random subset stands in for the rest.  The stop tokens
    are always included because finishing is what the training is for.
    """

    positions = np.arange(sample.prompt_length - 1, len(sample.input_ids) - 1)

    if len(positions) <= limit:
        return positions

    is_stop = np.isin(sample.input_ids[positions + 1], stop_token_ids)
    stops = positions[is_stop]

    sampled = np.random.default_rng(seed).choice(
        positions[~is_stop],
        size=max(limit - len(stops), 0),
        replace=False,
    )

    return np.sort(np.concatenate([stops, sampled]))


def completion_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    kd_weight: float,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CE on the transcript plus KL to the base model.

    Logits have shape (positions, vocab) and ``targets`` holds the next token
    at each position.  Returns (total, ce, kl).
    """

    student_logits = student_logits.float()

    cross_entropy = F.cross_entropy(student_logits, targets)

    distillation = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits.float() / temperature, dim=-1),
        reduction="batchmean",
    ) * temperature**2

    return (
        cross_entropy + kd_weight * distillation,
        cross_entropy,
        distillation,
    )


def _input_device(model: torch.nn.Module) -> torch.device:
    embedding = model.get_input_embeddings()

    if embedding is None or not hasattr(embedding, "weight"):
        raise ValueError("Model does not expose input embeddings")

    return embedding.weight.device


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

    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules=list(LORA_TARGET_MODULES),
            bias="none",
            inference_mode=False,
        ),
    )

    trainable_parameters = [
        parameter
        for parameter in peft_model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError(
            "LoRA setup produced no trainable parameters. "
            f"Check target modules: {LORA_TARGET_MODULES}"
        )

    trainable = sum(parameter.numel() for parameter in trainable_parameters)
    total = sum(parameter.numel() for parameter in peft_model.parameters())

    LOGGER.info(
        "LoRA trainable parameters: %d / %d (%.2f%%)",
        trainable,
        total,
        100.0 * trainable / total,
    )

    return peft_model, trainable_parameters


# ============================================================================
# Checkpoints
# ============================================================================

def checkpoint_dirs(output_dir: Path) -> list[Path]:
    """Finished adapter checkpoints, oldest first."""

    return sorted(
        path
        for path in output_dir.glob(f"{CHECKPOINT_PREFIX}*")
        if path.is_dir()
    )


def _save_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: Path,
) -> None:
    """
    Write one adapter checkpoint.

    The directory appears under its final name only once complete, so a
    killed run can never resume from a partial checkpoint.  Only the newest
    checkpoint keeps its optimizer state, which is twice the adapter's size.
    """

    previous = checkpoint_dirs(output_dir)

    target = output_dir / f"{CHECKPOINT_PREFIX}{step:06d}"
    temporary = output_dir / f".{target.name}.tmp"
    shutil.rmtree(temporary, ignore_errors=True)

    model.save_pretrained(temporary, save_embedding_layers=False)
    torch.save(
        {
            "step": step,
            "optimizer_state_dict": optimizer.state_dict(),
        },
        temporary / TRAINER_STATE_FILE,
    )
    temporary.rename(target)

    for path in previous:
        (path / TRAINER_STATE_FILE).unlink(missing_ok=True)

    LOGGER.info("Saved adapter checkpoint: %s", target)


def _load_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint: Path,
) -> int:
    """Restore adapter and optimizer state; returns the finished step count."""

    from peft import load_peft_weights, set_peft_model_state_dict

    result = set_peft_model_state_dict(
        model,
        load_peft_weights(str(checkpoint)),
        adapter_name="default",
    )

    if result is not None and result.unexpected_keys:
        raise RuntimeError(
            f"Adapter keys did not match model: {result.unexpected_keys[:5]}"
        )

    state = torch.load(
        checkpoint / TRAINER_STATE_FILE,
        map_location="cpu",
        weights_only=False,
    )

    optimizer.load_state_dict(state["optimizer_state_dict"])
    _enable_fused_state(optimizer)

    return int(state["step"])


def _check_training_config(path: Path, config: dict[str, Any]) -> None:
    """Refuse to continue a run under settings that would change its meaning."""

    if not path.exists():
        path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        return

    saved = json.loads(path.read_text(encoding="utf-8"))

    if saved != config:
        raise ValueError(
            f"{path} was written with {saved}, but this run has {config}. "
            "Set finetune.adapters_dir to a new directory, or delete that "
            "one to start over."
        )


# ============================================================================
# Training
# ============================================================================

def train_adapters(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    settings: ProjectSettings,
) -> Path:
    """Train adapters on the transcripts; rerunning resumes the last checkpoint."""

    finetune = settings.finetune
    instruction = settings.calibration.chat_instruction

    if not instruction:
        raise ValueError("calibration.chat_instruction is required")

    output_dir = settings.project_root / finetune.adapters_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_transcripts(
        settings.project_root / finetune.transcripts_file
    )
    samples = build_samples(
        rows,
        tokenizer,
        instruction,
        finetune.max_length,
    )

    _check_training_config(
        output_dir / TRAINING_CONFIG_FILE,
        {
            "transcripts": len(rows),
            "max_length": finetune.max_length,
            "loss_positions": finetune.loss_positions,
            "gradient_accumulation": finetune.gradient_accumulation,
            "learning_rate": finetune.learning_rate,
            "weight_decay": finetune.weight_decay,
            "kd_weight": finetune.kd_weight,
            "temperature": finetune.temperature,
            "max_grad_norm": finetune.max_grad_norm,
            "lora": [LORA_RANK, LORA_ALPHA, LORA_DROPOUT, *LORA_TARGET_MODULES],
        },
    )

    peft_model, trainable_parameters = _prepare_lora_model(model)

    repaired = repair_triton_autotuners()

    if repaired:
        LOGGER.info(
            "Repaired %d Triton autotuners for gptqmodel's patch",
            repaired,
        )

    optimizer = _make_optimizer(
        trainable_parameters,
        finetune.learning_rate,
        finetune.weight_decay,
    )

    device = _input_device(peft_model)

    peft_model.train()
    peft_model.config.use_cache = False

    checkpointed, decoder_layers = _configure_gradient_checkpointing(
        peft_model,
        finetune.checkpoint_layers,
    )

    LOGGER.info(
        "Gradient checkpointing on %d / %d decoder layers",
        checkpointed,
        decoder_layers,
    )

    step = 0
    checkpoints = checkpoint_dirs(output_dir)

    if checkpoints:
        step = _load_checkpoint(
            model=peft_model,
            optimizer=optimizer,
            checkpoint=checkpoints[-1],
        )
        LOGGER.info("Resuming from step %d: %s", step, checkpoints[-1])

    stop_token_ids = [
        tokenizer.convert_tokens_to_ids("</think>"),
        tokenizer.eos_token_id,
    ]

    accumulation = finetune.gradient_accumulation
    seen = step * accumulation
    order_epoch = -1
    order: list[int] = []
    running = torch.zeros(2, device=device)

    optimizer.zero_grad(set_to_none=True)

    while step < finetune.max_steps:

        epoch, position = divmod(seen, len(samples))

        if epoch != order_epoch:
            order = epoch_order(len(samples), epoch)
            order_epoch = epoch

        sample = samples[order[position]]

        input_ids = torch.from_numpy(sample.input_ids)[None].to(device)

        positions = torch.from_numpy(
            select_loss_positions(
                sample,
                finetune.loss_positions,
                stop_token_ids,
                SEED + seen,
            )
        ).to(device)
        targets = input_ids[0, positions + 1]

        with torch.no_grad(), peft_model.disable_adapter():
            teacher_logits = peft_model(
                input_ids=input_ids,
                logits_to_keep=positions,
            ).logits[0]

        student_logits = peft_model(
            input_ids=input_ids,
            logits_to_keep=positions,
        ).logits[0]

        loss, cross_entropy, distillation = completion_loss(
            student_logits,
            teacher_logits,
            targets,
            kd_weight=finetune.kd_weight,
            temperature=finetune.temperature,
        )

        (loss / accumulation).backward()

        running[0] += cross_entropy.detach().float()
        running[1] += distillation.detach().float()

        del student_logits, teacher_logits, loss

        seen += 1

        if seen % accumulation:
            continue

        clip_grad_norm_(trainable_parameters, finetune.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % LOG_EVERY_STEPS == 0:
            means = running / (LOG_EVERY_STEPS * accumulation)
            running.zero_()

            LOGGER.info(
                "Step %d/%d | epoch %.2f | ce %.4f | kl %.4f",
                step,
                finetune.max_steps,
                seen / len(samples),
                float(means[0]),
                float(means[1]),
            )

        if step % finetune.save_every_steps == 0 or step == finetune.max_steps:
            _save_checkpoint(
                model=peft_model,
                optimizer=optimizer,
                step=step,
                output_dir=output_dir,
            )

    return output_dir


def merge_adapter(
    model: PreTrainedModel,
    adapter: Path,
) -> PreTrainedModel:
    """Return ``model`` with an adapter checkpoint merged into its weights."""

    from peft import PeftModel

    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()

    if not isinstance(merged, PreTrainedModel):
        raise TypeError(
            "Merged LoRA model is not a Hugging Face PreTrainedModel"
        )

    return merged


class TransferLearningStage(CompressionStage):
    """
    Merge the selected LoRA adapter into the base model.

    Public API intentionally remains:

        TransferLearningStage().apply(context)

    Training and selection happen ahead of compression, so GPTQ receives a
    normal Hugging Face model here.
    """

    def apply(self, context: CompressionContext) -> None:

        settings: ProjectSettings = context.settings

        if not isinstance(context.model, PreTrainedModel):
            raise TypeError(
                "TransferLearningStage requires a "
                "HuggingFace PreTrainedModel"
            )

        adapter_path = settings.finetune.adapter_path

        if not adapter_path:
            raise ValueError(
                "finetune.adapter_path is not set. Run train_lora.py and "
                "evaluation/select_adapter.py first."
            )

        adapter = settings.project_root / adapter_path

        if not adapter.is_dir():
            raise FileNotFoundError(f"LoRA adapter not found: {adapter}")

        LOGGER.info("Merging LoRA adapter: %s", adapter)

        context.model = merge_adapter(context.model, adapter)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
