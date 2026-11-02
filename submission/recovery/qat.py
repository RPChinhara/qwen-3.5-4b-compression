"""Quantization-aware finetuning for the low-bit tier.

Linear weights train as float32 behind a straight-through fake quantizer, with
the scales frozen at the start. GPTQ does not run afterwards: it would recompute
the scales and redo the rounding the training adapted to, so the trained codes
are stored directly (see ``compression/lowbit.py``).
"""

from __future__ import annotations

import copy
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_, parametrize
from transformers import AutoTokenizer, PreTrainedModel

from ..compression.base import CompressionArtifact, CompressionContext, CompressionStage
from ..compression.gptq import repair_triton_autotuners
from ..compression.lowbit import MIN_SCALE, LowBitWeight, initial_scales, quantize_codes
from ..compression.utils import ProjectSettings, get_logger
from .transfer_learning import (
    CHECKPOINT_PREFIX,
    LOG_EVERY_STEPS,
    LORA_TARGET_MODULES,
    SEED,
    TRAINER_STATE_FILE,
    TRAINING_CONFIG_FILE,
    _check_training_config,
    _configure_gradient_checkpointing,
    _enable_fused_state,
    _input_device,
    _make_optimizer,
    build_samples,
    checkpoint_dirs,
    completion_loss,
    epoch_order,
    load_transcripts,
    select_loss_positions,
)


LOGGER = get_logger("recovery.qat")

WEIGHTS_FILE = "weights.safetensors"

# Float32 weights, gradients, Adam state and the teacher pass 76 GB, the limit
# eval_submission.py sets. vLLM starts only after this process has exited.
GPU_MEMORY_FRACTION = 0.95


class _FakeQuantizedWeight(nn.Module):
    """Show the BF16 quantized weight; gradients reach the float32 original."""

    def __init__(
        self,
        scales: torch.Tensor,
        *,
        bits: int,
        group_size: int,
        learn_scales: bool = False,
    ) -> None:
        super().__init__()
        if learn_scales:
            self.scales = nn.Parameter(scales)
        else:
            self.register_buffer("scales", scales)
        self.bits = bits
        self.group_size = group_size

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        codes = quantize_codes(
            weight.detach(),
            self.scales.detach(),
            self.bits,
            self.group_size,
        )
        rounded = codes.float() * self.scales.repeat_interleave(
            self.group_size,
            dim=1,
        )[:, :weight.shape[1]]
        return (weight - weight.detach() + rounded).to(torch.bfloat16)


def quantized_modules(model: nn.Module) -> dict[str, nn.Linear]:
    """The same Linear layers GPTQ quantizes."""
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and name.rsplit(".", 1)[-1] in LORA_TARGET_MODULES
    }


def install_fake_quantization(
    modules: dict[str, nn.Linear],
    *,
    bits: int,
    group_size: int,
    scale_factor: float,
    init: dict[str, torch.Tensor] | None = None,
    learn_scales: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """
    Set each layer's scales and make its weight a float32 fake-quantized one.

    ``init`` holds ``evaluation/export_gptq_init.py`` output: GPTQ's weights,
    scales and bits replace the merged weights and their rounded scales.
    """
    scales: dict[str, torch.Tensor] = {}
    layer_bits: dict[str, int] = {}

    for name, module in modules.items():
        weight = module.weight.detach().float()

        if init is None:
            layer_bits[name] = bits
            scales[name] = initial_scales(weight, bits, group_size, scale_factor)
        else:
            device = weight.device
            weight = init[f"{name}.weight"].float().to(device)
            layer_bits[name] = int(init[f"{name}.bits"].item())
            scales[name] = (
                init[f"{name}.scales"]
                .clamp_min(MIN_SCALE)
                .to(torch.float16)
                .to(torch.float32)
                .to(device)
            )

        module.weight = nn.Parameter(weight)
        parametrize.register_parametrization(
            module,
            "weight",
            _FakeQuantizedWeight(
                scales[name],
                bits=layer_bits[name],
                group_size=group_size,
                learn_scales=learn_scales,
            ),
            unsafe=True,
        )

        if learn_scales:
            scales[name] = module.parametrizations.weight[0].scales

    return scales, layer_bits


def _save_checkpoint(
    *,
    modules: dict[str, nn.Linear],
    scales: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: Path,
) -> None:
    """Write one checkpoint; a killed run never sees a partial one."""
    previous = checkpoint_dirs(output_dir)

    target = output_dir / f"{CHECKPOINT_PREFIX}{step:06d}"
    temporary = output_dir / f".{target.name}.tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir()

    tensors = {
        f"{name}.weight": module.parametrizations.weight.original.detach().cpu()
        for name, module in modules.items()
    }
    tensors.update(
        {f"{name}.scales": value.detach().cpu() for name, value in scales.items()}
    )
    save_file(tensors, temporary / WEIGHTS_FILE)
    torch.save(
        {
            "step": step,
            "optimizer_state_dict": optimizer.state_dict(),
        },
        temporary / TRAINER_STATE_FILE,
    )
    temporary.rename(target)

    # Weights plus optimizer state are about 42 GB, so keep only the newest.
    for path in previous:
        shutil.rmtree(path)

    LOGGER.info("Saved QAT checkpoint: %s", target)


def _load_checkpoint(
    *,
    modules: dict[str, nn.Linear],
    scales: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    checkpoint: Path,
) -> int:
    """Restore weights, scales and optimizer; returns the finished step count."""
    tensors = load_file(checkpoint / WEIGHTS_FILE)

    with torch.no_grad():
        for name, module in modules.items():
            original = module.parametrizations.weight.original
            original.copy_(tensors[f"{name}.weight"].to(original.device))
            scales[name].copy_(tensors[f"{name}.scales"].to(scales[name].device))

    state = torch.load(
        checkpoint / TRAINER_STATE_FILE,
        map_location="cpu",
        weights_only=False,
    )
    optimizer.load_state_dict(state["optimizer_state_dict"])
    _enable_fused_state(optimizer)

    return int(state["step"])


def train_low_bit(
    model: PreTrainedModel,
    tokenizer,
    settings: ProjectSettings,
) -> dict[str, LowBitWeight]:
    """Finetune ``model`` under fake quantization and return its final codes."""
    qat = settings.qat
    finetune = settings.finetune
    instruction = settings.calibration.chat_instruction

    if not instruction:
        raise ValueError("calibration.chat_instruction is required")

    output_dir = settings.project_root / qat.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_transcripts(settings.project_root / finetune.transcripts_file)
    samples = build_samples(rows, tokenizer, instruction, qat.max_length)

    # Only recorded when set, so older checkpoints stay resumable.
    start = (
        {
            "init_file": qat.init_file,
            "scale_learning_rate": qat.scale_learning_rate,
        }
        if qat.init_file
        else {}
    )

    _check_training_config(
        output_dir / TRAINING_CONFIG_FILE,
        {
            **start,
            "transcripts": len(rows),
            "bits": qat.bits,
            "group_size": qat.group_size,
            "scale_factor": qat.scale_factor,
            "learning_rate": qat.learning_rate,
            "max_length": qat.max_length,
            "loss_positions": qat.loss_positions,
            "gradient_accumulation": finetune.gradient_accumulation,
            "kd_weight": finetune.kd_weight,
            "temperature": finetune.temperature,
            "max_grad_norm": finetune.max_grad_norm,
            "adapter": finetune.adapter_path,
        },
    )

    device = _input_device(model)

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)

    teacher = copy.deepcopy(model)
    teacher.eval()
    teacher.requires_grad_(False)
    teacher.config.use_cache = False

    model.requires_grad_(False)
    modules = quantized_modules(model)
    learn_scales = qat.scale_learning_rate > 0
    scales, layer_bits = install_fake_quantization(
        modules,
        bits=qat.bits,
        group_size=qat.group_size,
        scale_factor=qat.scale_factor,
        init=(
            load_file(settings.project_root / qat.init_file)
            if qat.init_file
            else None
        ),
        learn_scales=learn_scales,
    )

    parameters = [
        module.parametrizations.weight.original
        for module in modules.values()
    ]
    LOGGER.info(
        "QAT on %d layers, %.3fB float32 weights, bits %s",
        len(modules),
        sum(parameter.numel() for parameter in parameters) / 1e9,
        sorted(set(layer_bits.values())),
    )

    repair_triton_autotuners()

    optimizer = _make_optimizer(parameters, qat.learning_rate, 0.0)
    scale_parameters = list(scales.values()) if learn_scales else []

    if learn_scales:
        optimizer.add_param_group(
            {"params": scale_parameters, "lr": qat.scale_learning_rate}
        )

    model.train()
    model.config.use_cache = False
    _configure_gradient_checkpointing(model, finetune.checkpoint_layers)

    step = 0
    checkpoints = checkpoint_dirs(output_dir)

    if checkpoints:
        step = _load_checkpoint(
            modules=modules,
            scales=scales,
            optimizer=optimizer,
            checkpoint=checkpoints[-1],
        )
        LOGGER.info("Resuming QAT from step %d: %s", step, checkpoints[-1])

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

    while step < qat.max_steps:

        epoch, position = divmod(seen, len(samples))

        if epoch != order_epoch:
            order = epoch_order(len(samples), epoch)
            order_epoch = epoch

        sample = samples[order[position]]

        input_ids = torch.from_numpy(sample.input_ids)[None].to(device)

        positions = torch.from_numpy(
            select_loss_positions(
                sample,
                qat.loss_positions,
                stop_token_ids,
                SEED + seen,
            )
        ).to(device)
        targets = input_ids[0, positions + 1]

        with torch.no_grad():
            teacher_logits = teacher(
                input_ids=input_ids,
                logits_to_keep=positions,
            ).logits[0]

        student_logits = model(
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

        clip_grad_norm_(parameters, finetune.max_grad_norm)

        # Scale gradients sum whole groups, so they must not shrink the weights'.
        if learn_scales:
            clip_grad_norm_(scale_parameters, finetune.max_grad_norm)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if learn_scales:
            with torch.no_grad():
                for parameter in scale_parameters:
                    parameter.clamp_(min=MIN_SCALE)

        if step % LOG_EVERY_STEPS == 0:
            means = running / (LOG_EVERY_STEPS * accumulation)
            running.zero_()

            LOGGER.info(
                "QAT step %d/%d | epoch %.2f | ce %.4f | kl %.4f | gpu peak %.1f GB",
                step,
                qat.max_steps,
                seen / len(samples),
                float(means[0]),
                float(means[1]),
                torch.cuda.max_memory_allocated() / 1e9,
            )

        if step % qat.save_every_steps == 0 or step == qat.max_steps:
            _save_checkpoint(
                modules=modules,
                scales=scales,
                optimizer=optimizer,
                step=step,
                output_dir=output_dir,
            )

    del teacher, optimizer

    weights: dict[str, LowBitWeight] = {}

    with torch.no_grad():
        for name, module in modules.items():
            original = module.parametrizations.weight.original
            stored = scales[name].detach().to(torch.float16)
            weights[f"{name}.weight"] = LowBitWeight(
                codes=quantize_codes(
                    original,
                    stored.float(),
                    layer_bits[name],
                    qat.group_size,
                ).cpu(),
                scales=stored.cpu(),
                bits=layer_bits[name],
            )

    for module in modules.values():
        parametrize.remove_parametrizations(
            module,
            "weight",
            leave_parametrized=False,
        )

    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    return weights


class QATStage(CompressionStage):
    """Train the merged model under fake quantization, ahead of serialization."""

    def apply(self, context: CompressionContext) -> None:
        settings = context.settings

        tokenizer = AutoTokenizer.from_pretrained(
            settings.model.base_model,
            trust_remote_code=settings.model.trust_remote_code,
        )

        context.artifacts[CompressionArtifact.LOW_BIT_WEIGHTS] = train_low_bit(
            context.model,
            tokenizer,
            settings,
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
