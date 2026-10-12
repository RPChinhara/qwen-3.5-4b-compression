from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Dataset

from transformers import (
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..calibration.dataset import CalibrationDataset
from ..compression.utils import ProjectSettings, get_logger
from .checkpoint import (
    load_recovery_checkpoint,
    recovery_checkpoint_exists,
    save_recovery_checkpoint,
)

LOGGER = get_logger("recovery.sparse_finetuning")

IGNORE_INDEX = -100


# ============================================================================
# Dataset
# ============================================================================


class TextDataset(Dataset[str]):
    def __init__(self, samples: tuple[str, ...]) -> None:
        self._samples = samples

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


# ============================================================================
# Batch preparation
# ============================================================================


def _prepare_batch(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Tokenize raw text and prepare causal LM inputs."""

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

    batch["labels"] = batch["input_ids"].clone()

    # Padding tokens should not contribute to the causal loss.
    if "attention_mask" in batch:
        batch["labels"] = batch["labels"].masked_fill(
            batch["attention_mask"] == 0,
            IGNORE_INDEX,
        )

    return batch


# ============================================================================
# Sparse mask handling
# ============================================================================


def _move_masks_to_device(
    masks: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        name: mask.to(device=device)
        for name, mask in masks.items()
    }


def _get_parameter_for_mask(
    model: torch.nn.Module,
    name: str,
) -> torch.nn.Parameter | None:
    """
    Return the actual underlying parameter corresponding to a SparseGPT
    mask name.

    Normally:

        mask name:
            layers.X.foo.weight

        parameter:
            layers.X.foo.weight

    With PyTorch parametrization:

        mask name:
            layers.X.foo.weight

        actual parameter:
            layers.X.foo.parametrizations.weight.original
    """

    parameters = dict(model.named_parameters())

    # Normal, non-parametrized parameter.
    parameter = parameters.get(name)

    if parameter is not None:
        return parameter

    # Parametrized weight.
    #
    # Convert:
    #
    #   foo.weight
    #
    # into:
    #
    #   foo.parametrizations.weight.original
    #
    if name.endswith(".weight"):
        parametrized_name = (
            name[:-len(".weight")]
            + ".parametrizations.weight.original"
        )

        parameter = parameters.get(parametrized_name)

        if parameter is not None:
            return parameter

    return None


def _apply_gradient_masks(
    model: torch.nn.Module,
    masks: dict[str, torch.Tensor],
) -> None:
    """
    Prevent optimizer updates to SparseGPT-pruned weights.

    Works both for ordinary parameters and parameters hidden underneath
    PyTorch parametrizations.
    """

    for name, mask in masks.items():

        parameter = _get_parameter_for_mask(
            model,
            name,
        )

        if parameter is None:
            continue

        if parameter.grad is None:
            continue

        parameter.grad.mul_(
            mask.to(
                device=parameter.grad.device,
                dtype=parameter.grad.dtype,
            )
        )


@torch.no_grad()
def _apply_weight_masks(
    model: torch.nn.Module,
    masks: dict[str, torch.Tensor],
) -> None:
    """
    Hard-project the underlying BF16 parameters back onto the SparseGPT
    sparsity pattern.
    """

    for name, mask in masks.items():

        parameter = _get_parameter_for_mask(
            model,
            name,
        )

        if parameter is None:
            continue

        parameter.mul_(
            mask.to(
                device=parameter.device,
                dtype=parameter.dtype,
            )
        )


@torch.inference_mode()
def _verify_masks(
    model: torch.nn.Module,
    masks: dict[str, torch.Tensor],
) -> None:
    """
    Verify the actual underlying BF16 parameters.

    This deliberately checks the original trainable parameter rather than
    the fake-quantized parametrized view.
    """

    for name, mask in masks.items():

        parameter = _get_parameter_for_mask(
            model,
            name,
        )

        if parameter is None:
            raise KeyError(
                f"Could not find parameter corresponding to mask: {name}"
            )

        mask = mask.to(parameter.device)

        pruned_values = parameter[mask == 0]

        if not torch.allclose(
            pruned_values,
            torch.zeros_like(pruned_values),
        ):
            max_violation = (
                pruned_values.abs().max().item()
                if pruned_values.numel() > 0
                else 0.0
            )

            raise AssertionError(
                f"Sparsity violation detected in {name}; "
                f"max pruned-weight magnitude = {max_violation:.6e}"
            )


# ============================================================================
# Fake quantization
# ============================================================================


def _fake_quantize_weight(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
    bits: int = 4,
) -> torch.Tensor:
    """
    GPTQ-compatible symmetric groupwise fake quantization.

    Matches the quantization grid used by the downstream GPTQ stage:

        bits=4
        group_size=128
        symmetric quantization

    The underlying BF16 weight remains trainable through an STE.

    IMPORTANT:
        This is NOT GPTQ itself. GPTQ's Hessian-aware error compensation
        and sequential quantization are still performed by GPTQModel after
        QAD.
    """

    if bits != 4:
        raise ValueError(
            f"Only 4-bit fake quantization is supported, got {bits}"
        )

    if weight.ndim != 2:
        raise ValueError(
            "Expected a 2-D weight matrix, "
            f"got {tuple(weight.shape)}"
        )

    rows, columns = weight.shape

    if columns % group_size != 0:
        raise ValueError(
            f"Weight shape {tuple(weight.shape)} is not divisible "
            f"by group_size={group_size}"
        )

    qmax = (1 << (bits - 1)) - 1  # 7 for INT4

    grouped = weight.reshape(
        rows,
        columns // group_size,
        group_size,
    )

    # --------------------------------------------------------------
    # GPTQ-compatible symmetric scale.
    #
    # The scale is NOT part of the gradient graph.
    # The BF16 weight itself remains fully trainable.
    # --------------------------------------------------------------
    with torch.no_grad():
        scale = (
            grouped.abs()
            .amax(dim=-1, keepdim=True)
            .clamp_min(1e-8)
            / qmax
        )

    quantized = torch.round(
        grouped / scale
    ).clamp(
        -qmax,
        qmax,
    )

    dequantized = quantized * scale
    dequantized = dequantized.reshape_as(weight)

    # --------------------------------------------------------------
    # Straight-through estimator.
    #
    # Forward:
    #     dequantized
    #
    # Backward:
    #     identity through the original BF16 weight
    # --------------------------------------------------------------
    return weight + (dequantized - weight).detach()


class _FakeQuantWeight(nn.Module):
    """
    Parametrization that exposes a GPTQ-compatible fake INT4 weight
    while keeping the underlying BF16 parameter trainable.
    """

    def __init__(
        self,
        *,
        group_size: int,
        bits: int,
    ) -> None:
        super().__init__()

        self.group_size = group_size
        self.bits = bits

    def forward(
        self,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        return _fake_quantize_weight(
            weight,
            group_size=self.group_size,
            bits=self.bits,
        )


def _iter_linear_modules(
    model: torch.nn.Module,
):
    """
    Yield Linear modules that will actually be GPTQ-quantized.

    The real GPTQ configuration uses:
        lm_head=False

    Therefore the LM head must remain BF16 during QAD as well.
    """
    lm_head = getattr(model, "lm_head", None)

    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue

        # Match GPTQModel(... lm_head=False).
        if module is lm_head:
            LOGGER.info(
                "Skipping fake GPTQ quantization for lm_head: %s",
                module_name,
            )
            continue

        yield module_name, module


def _iter_embedding_modules(
    model: torch.nn.Module,
):
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            yield module_name, module


def _fake_quantize_embeddings(
    model: torch.nn.Module,
    *,
    group_size: int,
    bits: int,
) -> list[tuple[nn.Module, Any]]:
    """
    Install fake INT4 quantization on embedding weights.

    Returns enough information to remove the parametrizations afterwards.
    """

    installed = []

    try:
        from torch.nn.utils import parametrize
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch parametrization API is required for QAD fake quantization."
        ) from exc

    for module_name, module in _iter_embedding_modules(model):
        if module.weight.ndim != 2:
            continue

        rows, columns = module.weight.shape

        if columns % group_size != 0:
            LOGGER.warning(
                "Skipping fake INT4 embedding quantization for %s: "
                "embedding dimension %d is not divisible by group size %d",
                module_name,
                columns,
                group_size,
            )
            continue

        parametrize.register_parametrization(
            module,
            "weight",
            _FakeQuantWeight(
                group_size=group_size,
                bits=bits,
            ),
        )

        installed.append(module)

        LOGGER.info(
            "Installed fake INT%d embedding quantization: %s",
            bits,
            module_name,
        )

    return installed


def _fake_quantize_linear_weights(
    model: torch.nn.Module,
    *,
    group_size: int,
    bits: int,
) -> list[nn.Module]:
    """
    Install fake INT4 quantization on Linear weights.

    The underlying BF16 weights remain trainable.
    """

    from torch.nn.utils import parametrize

    installed = []

    for module_name, module in _iter_linear_modules(model):
        if module.weight.ndim != 2:
            continue

        rows, columns = module.weight.shape

        if columns % group_size != 0:
            LOGGER.warning(
                "Skipping fake INT%d quantization for %s: "
                "weight shape %s is not divisible by group size %d",
                bits,
                module_name,
                tuple(module.weight.shape),
                group_size,
            )
            continue

        parametrize.register_parametrization(
            module,
            "weight",
            _FakeQuantWeight(
                group_size=group_size,
                bits=bits,
            ),
        )

        installed.append(module)

    LOGGER.info(
        "Installed fake INT%d quantization on %d Linear layers",
        bits,
        len(installed),
    )

    return installed


def _remove_fake_quantization(
    modules: Sequence[nn.Module],
) -> None:
    """Remove all fake-quant parametrizations."""

    from torch.nn.utils import parametrize

    for module in modules:
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(
                module,
                "weight",
                leave_parametrized=False,
            )


# ============================================================================
# Distillation loss
# ============================================================================


def _logits_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """
    NVIDIA-style logit KD loss.

    This follows:

        student = log_softmax(student / T)
        teacher = softmax(teacher / T)
        KL(student || teacher)
        loss *= T^2

    The causal shift is applied before computing the loss.
    """

    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Student and teacher logits must have identical shapes: "
            f"{tuple(student_logits.shape)} vs "
            f"{tuple(teacher_logits.shape)}"
        )

    if temperature <= 0:
        raise ValueError(
            f"temperature must be positive, got {temperature}"
        )

    student_logits = student_logits[..., :-1, :].float()
    teacher_logits = teacher_logits[..., :-1, :].float()

    shift_labels = labels[..., 1:]

    student_log_probs = F.log_softmax(
        student_logits / temperature,
        dim=-1,
    )

    teacher_probs = F.softmax(
        teacher_logits / temperature,
        dim=-1,
    ).detach()

    per_token_loss = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="none",
    ).sum(dim=-1)

    mask = shift_labels != IGNORE_INDEX

    valid_tokens = mask.sum()

    if valid_tokens == 0:
        return per_token_loss.sum() * 0.0

    loss = (
        per_token_loss * mask
    ).sum() / valid_tokens

    return loss * temperature**2


# ============================================================================
# Optimizer
# ============================================================================


def _build_optimizer(
    model: torch.nn.Module,
    settings: ProjectSettings,
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=settings.finetune.learning_rate,
        weight_decay=settings.finetune.weight_decay,
    )


# ============================================================================
# Teacher
# ============================================================================


def _load_teacher(
    settings: ProjectSettings,
    *,
    device: torch.device,
    student: PreTrainedModel,
) -> PreTrainedModel:
    """
    Load a separate frozen BF16 teacher.

    We use the same model class as the student so Qwen3.5's multimodal
    architecture remains compatible.
    """

    LOGGER.info(
        "Loading BF16 teacher from %s",
        settings.model.base_model,
    )

    teacher_class = type(student)

    teacher = teacher_class.from_pretrained(
        settings.model.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=settings.model.trust_remote_code,
        low_cpu_mem_usage=True,
    )

    teacher.to(device=device) # type: ignore

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    LOGGER.info(
        "Teacher loaded: %.3fB parameters",
        sum(p.numel() for p in teacher.parameters()) / 1e9,
    )

    return teacher


# ============================================================================
# QAD configuration
# ============================================================================


@dataclass(frozen=True)
class _QADConfig:
    """
    Internal QAD configuration.

    Existing ProjectSettings remains the source of truth for normal
    fine-tuning settings.

    Optional QAD-specific settings can be added later without changing
    this file's core training logic.
    """

    temperature: float = 1.0
    group_size: int = 128
    bits: int = 4


def _get_qad_config(
    settings: ProjectSettings,
) -> _QADConfig:
    """
    Read optional QAD settings if they exist.

    This intentionally uses getattr so we do NOT have to modify the
    ProjectSettings dataclass just to get the first QAD implementation running.
    """

    finetune = settings.finetune

    config = _QADConfig(
        temperature=float(
            getattr(
                finetune,
                "temperature",
                1.0,
            )
        ),
        group_size=int(
            getattr(
                finetune,
                "quant_group_size",
                settings.gptq.group_size,
            )
        ),
        bits=int(
            getattr(
                finetune,
                "quant_bits",
                settings.gptq.bits,
            )
        ),
    )

    # QAD fake quantization must model the actual downstream GPTQ setup.
    if config.bits != settings.gptq.bits:
        raise ValueError(
            "QAD fake-quant bits do not match GPTQ bits: "
            f"QAD={config.bits}, GPTQ={settings.gptq.bits}"
        )

    if config.group_size != settings.gptq.group_size:
        raise ValueError(
            "QAD fake-quant group size does not match GPTQ group size: "
            f"QAD={config.group_size}, "
            f"GPTQ={settings.gptq.group_size}"
        )

    return config


# ============================================================================
# QAD training
# ============================================================================


def sparse_finetune(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: CalibrationDataset,
    masks: dict[str, torch.Tensor],
    settings: ProjectSettings,
) -> None:
    """
    Recover accuracy after SparseGPT 2:4 pruning using QAD.

    Pipeline:

        SparseGPT 2:4 BF16 student
                    |
                    v
        fake INT4 weights + fake INT4 embeddings
                    |
                    v
              student logits
                    |
                    | KL
                    v
              BF16 teacher
                    |
                    v
                gradients
                    |
                    v
        mask gradients + optimizer step
                    |
                    v
        re-apply SparseGPT masks

    The actual GPTQ compression happens later in the compression pipeline.
    """

    device = next(model.parameters()).device

    qad_config = _get_qad_config(settings)

    LOGGER.info(
        "QAD configuration: temperature=%.3f, group_size=%d, bits=%d",
        qad_config.temperature,
        qad_config.group_size,
        qad_config.bits,
    )

    # ----------------------------------------------------------------------
    # Move masks once.
    # ----------------------------------------------------------------------

    masks = _move_masks_to_device(
        masks,
        device,
    )

    # ----------------------------------------------------------------------
    # Student setup.
    # ----------------------------------------------------------------------

    was_training = model.training

    model.train()

    model.gradient_checkpointing_enable()

    model.config.use_cache = False

    # Make absolutely sure the student starts from a valid SparseGPT state.
    _apply_weight_masks(
        model,
        masks,
    )

    # ----------------------------------------------------------------------
    # Teacher.
    # ----------------------------------------------------------------------

    teacher = _load_teacher(
        settings,
        device=device,
        student=model,
    )

    # ----------------------------------------------------------------------
    # Fake quantization.
    #
    # Underlying parameters remain BF16 and trainable.
    # Forward passes see fake INT4 weights.
    # ----------------------------------------------------------------------

    fake_quant_modules: list[nn.Module] = []

    try:
        fake_quant_modules.extend(
            _fake_quantize_linear_weights(
                model,
                group_size=qad_config.group_size,
                bits=qad_config.bits,
            )
        )

        fake_quant_modules.extend(
            _fake_quantize_embeddings(
                model,
                group_size=qad_config.group_size,
                bits=qad_config.bits,
            ) # type: ignore
        )

        # --------------------------------------------------------------
        # Data / optimizer.
        # --------------------------------------------------------------

        dataloader = _build_dataloader(
            dataset,
            settings,
        )

        optimizer = _build_optimizer(
            model,
            settings,
        )

        num_trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        LOGGER.info(
            "Trainable parameters: %d (%.3fB)",
            num_trainable,
            num_trainable / 1e9,
        )

        # --------------------------------------------------------------
        # Resume.
        # --------------------------------------------------------------

        start_epoch = 0

        if recovery_checkpoint_exists(settings):
            LOGGER.info(
                "Loading QAD recovery checkpoint"
            )

            start_epoch = load_recovery_checkpoint(
                model=model,
                optimizer=optimizer,
                settings=settings,
            )

            # The checkpoint contains the underlying BF16 parameters.
            # Re-apply the SparseGPT mask after loading.
            _apply_weight_masks(
                model,
                masks,
            )

            LOGGER.info(
                "Resuming QAD from epoch %d",
                start_epoch + 1,
            )

        # --------------------------------------------------------------
        # Training.
        # --------------------------------------------------------------

        for epoch in range(
            start_epoch,
            settings.finetune.epochs,
        ):
            epoch_loss = 0.0
            num_batches = 0

            for batch_texts in dataloader:
                batch = _prepare_batch(
                    texts=batch_texts,
                    tokenizer=tokenizer,
                    max_length=settings.calibration.max_length,
                    device=device,
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                # --------------------------------------------------
                # Student:
                #
                # underlying BF16 weights
                #       ↓
                # SparseGPT mask
                #       ↓
                # fake INT4
                #       ↓
                # logits
                # --------------------------------------------------

                student_outputs = model(
                    **batch
                )

                student_logits = student_outputs.logits

                # --------------------------------------------------
                # Teacher:
                #
                # Original BF16 model.
                #
                # No gradients are created.
                # --------------------------------------------------

                with torch.no_grad():
                    teacher_outputs = teacher(
                        **batch
                    )

                    teacher_logits = teacher_outputs.logits

                loss = _logits_distillation_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    labels=batch["labels"],
                    temperature=qad_config.temperature,
                )

                loss.backward()

                # --------------------------------------------------
                # Do NOT allow gradients to revive pruned weights.
                # --------------------------------------------------

                _apply_gradient_masks(
                    model,
                    masks,
                )

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    settings.finetune.max_grad_norm,
                )

                optimizer.step()

                # --------------------------------------------------
                # Hard projection:
                # make sure pruned weights remain exactly zero.
                # --------------------------------------------------

                _apply_weight_masks(
                    model,
                    masks,
                )

                epoch_loss += float(
                    loss.detach().cpu()
                )

                num_batches += 1

                del student_outputs
                del teacher_outputs
                del student_logits
                del teacher_logits
                del loss
                del batch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if __debug__:
                    _verify_masks(
                        model,
                        masks,
                    )

            if num_batches == 0:
                raise RuntimeError(
                    "QAD dataloader produced zero batches."
                )

            completed_epoch = epoch + 1

            mean_loss = (
                epoch_loss / num_batches
            )

            LOGGER.info(
                "QAD Epoch %d | KL loss %.6f",
                completed_epoch,
                mean_loss,
            )

            # ---------------------------
            # Checkpoint every epoch
            # ---------------------------
            save_recovery_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=completed_epoch,
                settings=settings,
            )

        LOGGER.info(
            "QAD recovery complete after %d epochs",
            settings.finetune.epochs,
        )

    finally:
        # --------------------------------------------------------------
        # Remove fake quantization.
        #
        # IMPORTANT:
        # The resulting model is still BF16 SparseGPT.
        # Real GPTQ happens later.
        # --------------------------------------------------------------

        if fake_quant_modules:
            _remove_fake_quantization(
                fake_quant_modules,
            )

        # Delete teacher before returning.
        del teacher

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.train(was_training)

        # Final sparsity verification.
        _verify_masks(
            model,
            masks,
        )