"""SparseGPT-style 2:4 structured pruning with memory-efficient calibration."""

from __future__ import annotations

import sys

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from ..calibration.dataset import load_calibration_dataset
from .base import (
    CompressionArtifact,
    CompressionContext,
    CompressionStage,
    PruningStatistics,
)
from .utils import get_logger


LOGGER = get_logger("compression.sparsegpt")

# Small enough to keep activation/Hessian update temporaries under control.
# This is the number of tokens processed in one X^T @ X operation.
_HESSIAN_CHUNK_SIZE = 256

# Row chunk size for SparseGPT error compensation.
# Smaller values reduce temporary VRAM at the cost of some additional kernels.
_COMPENSATION_ROW_CHUNK_SIZE = 512


class SparseGPTPruningStage(CompressionStage):
    """Prune eligible Linear weights to exact 2:4 sparsity with Hessian compensation."""

    def apply(
        self,
        context: CompressionContext,
    ) -> None:
        settings = context.settings

        if settings.pruning.pattern != "2:4":
            raise ValueError(
                "SparseGPT only supports 2:4 pruning, "
                f"got {settings.pruning.pattern!r}"
            )

        model = context.model

        modules = [
            (name, module)
            for name, module in model.named_modules()
            if self._is_eligible(name, module)
        ]

        LOGGER.info(
            "SparseGPT 2:4 pruning on %d Linear layers",
            len(modules),
        )

        tokenizer = AutoTokenizer.from_pretrained(
            settings.model.base_model,
            trust_remote_code=settings.model.trust_remote_code,
        )

        dataset = load_calibration_dataset(settings.calibration)
        input_device = _input_device(model)

        was_training = model.training
        masks: dict[str, torch.Tensor] = {}

        total_parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        prunable_parameters = 0
        zero_parameters = 0
        newly_pruned_parameters = 0

        model.eval()

        try:
            for name, module in tqdm(
                modules,
                total=len(modules),
                desc="SparseGPT pruning",
                unit="layer",
                disable=not sys.stderr.isatty(),
            ):
                if module.weight.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(
                        module.weight.device
                    )

                LOGGER.info(
                    "[SparseGPT] Processing %s | weight=%s | device=%s",
                    name,
                    tuple(module.weight.shape),
                    module.weight.device,
                )

                hessian = self._collect_hessian(
                    model=model,
                    module=module,
                    tokenizer=tokenizer,
                    samples=dataset.samples,
                    max_length=settings.calibration.max_length,
                    input_device=input_device,
                )

                keep_mask, zeros, newly_pruned = self._prune_linear(
                    module,
                    hessian,
                )

                # Only the CPU mask needs to survive until recovery.
                masks[f"{name}.weight"] = keep_mask.cpu()

                prunable_parameters += module.weight.numel()
                zero_parameters += zeros
                newly_pruned_parameters += newly_pruned

                LOGGER.info(
                    "[SparseGPT] %s: 2:4 sparsity=%.2f%%",
                    name,
                    zeros / module.weight.numel() * 100.0,
                )

                del keep_mask
                del hessian

                if module.weight.device.type == "cuda":
                    allocated = (
                        torch.cuda.max_memory_allocated(
                            module.weight.device
                        )
                        / 1024**3
                    )
                    reserved = (
                        torch.cuda.max_memory_reserved(
                            module.weight.device
                        )
                        / 1024**3
                    )

                    LOGGER.info(
                        "[SparseGPT] %s peak GPU memory: "
                        "%.2f GiB allocated, %.2f GiB reserved",
                        name,
                        allocated,
                        reserved,
                    )

                    # Release cached allocator blocks before the next layer.
                    torch.cuda.empty_cache()

        finally:
            model.train(was_training)

        context.artifacts[CompressionArtifact.MASKS] = masks

        context.artifacts[
            CompressionArtifact.PRUNING_STATISTICS
        ] = PruningStatistics(
            total_parameters=total_parameters,
            prunable_parameters=prunable_parameters,
            zero_parameters=zero_parameters,
            newly_pruned_parameters=newly_pruned_parameters,
        )

        LOGGER.info(
            "[SparseGPT] Complete: prunable=%d, zeros=%d, newly_pruned=%d",
            prunable_parameters,
            zero_parameters,
            newly_pruned_parameters,
        )

    @staticmethod
    def _is_eligible(
        name: str,
        module: torch.nn.Module,
    ) -> bool:
        """Return whether a Linear layer can receive an exact 2:4 mask."""

        if not isinstance(module, torch.nn.Linear):
            return False

        # Keep lm_head dense.
        if name == "lm_head" or name.endswith(".lm_head"):
            return False

        # 2:4 groups operate along the input dimension.
        return (
            module.weight.ndim == 2
            and module.weight.shape[1] % 4 == 0
        )

    @torch.inference_mode()
    def _collect_hessian(
        self,
        *,
        model: torch.nn.Module,
        module: torch.nn.Linear,
        tokenizer,
        samples: tuple[str, ...],
        max_length: int,
        input_device: torch.device,
    ) -> torch.Tensor:
        """
        Collect a damped FP32 Hessian approximation.

        Memory behavior:

            activation
                ↓
            flatten
                ↓
            process in small chunks
                ↓
            X_chunk.T @ X_chunk
                ↓
            accumulate directly into H
                ↓
            immediately release X_chunk

        No calibration activations are retained between samples.
        """

        columns = module.weight.shape[1]
        hessian_device = module.weight.device

        hessian = torch.zeros(
            (columns, columns),
            device=hessian_device,
            dtype=torch.float32,
        )

        token_count = 0

        def hook(
            _module: torch.nn.Module,
            inputs: tuple[object, ...],
            _output: object,
        ) -> None:
            nonlocal token_count

            tensor = next(
                (
                    value
                    for value in inputs
                    if isinstance(value, torch.Tensor)
                ),
                None,
            )

            if tensor is None or tensor.numel() == 0:
                return

            # Detach immediately. We never need autograd information.
            values = tensor.detach()

            if values.ndim == 1:
                values = values.unsqueeze(0)
            elif values.ndim > 2:
                values = values.reshape(-1, values.shape[-1])

            # Move only this layer's activation to the layer's device.
            values = values.to(
                device=hessian_device,
                dtype=torch.float32,
            )

            rows = values.shape[0]

            # Avoid computing X^T @ X over the entire activation tensor.
            for start in range(0, rows, _HESSIAN_CHUNK_SIZE):
                chunk = values[
                    start : start + _HESSIAN_CHUNK_SIZE
                ]

                hessian.addmm_(
                    chunk.transpose(0, 1),
                    chunk,
                )

                token_count += chunk.shape[0]

            # Explicitly release the activation copy.
            del values

        handle = module.register_forward_hook(hook)

        try:
            for sample_index, sample in enumerate(samples):
                encoded = tokenizer(
                    sample,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                )

                model_inputs = {
                    key: value.to(input_device)
                    for key, value in encoded.items()
                }

                model(**model_inputs)

                # Do not retain tokenized calibration samples.
                del model_inputs
                del encoded

                if (
                    hessian_device.type == "cuda"
                    and (sample_index + 1) % 16 == 0
                ):
                    torch.cuda.empty_cache()

        finally:
            handle.remove()

        if token_count == 0:
            del hessian
            raise ValueError(
                "SparseGPT did not collect any calibration activations"
            )

        # Convert the accumulated X^T X into an empirical second moment.
        hessian.div_(token_count)

        # Damping improves numerical stability before inversion.
        diagonal = torch.arange(
            columns,
            device=hessian_device,
        )

        damp = (
            0.01
            * torch.mean(
                torch.diag(hessian)
            )
        )

        if not torch.isfinite(damp) or damp <= 0:
            damp = hessian.new_tensor(1e-6)

        hessian[diagonal, diagonal] += damp

        LOGGER.debug(
            "[SparseGPT] Hessian collected: columns=%d tokens=%d",
            columns,
            token_count,
        )

        return hessian

    @torch.no_grad()
    def _prune_linear(
        self,
        module: torch.nn.Linear,
        hessian: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int]:
        """
        Apply SparseGPT-style pruning and enforce exact 2:4 sparsity.

        The compensation update is performed in row chunks so that:

            error[:, None] * inverse_row

        never materializes for the entire output dimension at once.
        """

        weight = module.weight.detach().to(
            dtype=torch.float32
        )

        try:
            inverse = torch.linalg.inv(hessian)
        except torch.linalg.LinAlgError:
            LOGGER.warning(
                "[SparseGPT] Hessian inversion failed; "
                "falling back to pseudoinverse"
            )
            inverse = torch.linalg.pinv(hessian)

        # The Hessian is no longer needed once the inverse has been created.
        del hessian

        diagonal = (
            torch.diag(inverse)
            .abs()
            .clamp_min(1e-8)
        )

        # SparseGPT importance scores.
        #
        # Reuse a tensor for the scores rather than keeping multiple
        # large intermediate tensors alive.
        scores = weight.square()
        scores.div_(
            diagonal.square().unsqueeze(0)
        )

        # Exact 2:4 mask.
        keep_mask = torch.zeros_like(
            weight,
            dtype=torch.bool,
        )

        for start in range(0, weight.shape[1], 4):
            group_scores = scores[
                :,
                start : start + 4,
            ]

            keep = torch.topk(
                group_scores,
                k=2,
                dim=1,
                largest=True,
            ).indices + start

            keep_mask.scatter_(
                1,
                keep,
                True,
            )

        del scores
        del diagonal

        # Work on a FP32 copy.
        corrected = weight.clone()

        rows = corrected.shape[0]
        columns = corrected.shape[1]

        # SparseGPT-style sequential error compensation.
        #
        # Process rows in chunks so the temporary outer product remains
        # bounded in memory.
        for column in range(columns):
            original = corrected[:, column].clone()

            pruned = torch.where(
                keep_mask[:, column],
                original,
                torch.zeros_like(original),
            )

            inverse_diagonal = (
                inverse[column, column]
                .abs()
                .clamp_min(1e-8)
            )

            error = (
                original - pruned
            ) / inverse_diagonal

            inverse_row = inverse[
                column,
                column:,
            ]

            for row_start in range(
                0,
                rows,
                _COMPENSATION_ROW_CHUNK_SIZE,
            ):
                row_end = min(
                    row_start + _COMPENSATION_ROW_CHUNK_SIZE,
                    rows,
                )

                error_chunk = error[
                    row_start:row_end
                ]

                corrected[
                    row_start:row_end,
                    column:,
                ].sub_(
                    error_chunk.unsqueeze(1)
                    * inverse_row.unsqueeze(0)
                )

            corrected[:, column] = pruned

            del original
            del pruned
            del error

        # Guarantee exact sparsity after compensation.
        corrected.masked_fill_(
            ~keep_mask,
            0,
        )

        module.weight.copy_(
            corrected.to(
                dtype=module.weight.dtype
            )
        )

        self._validate_2_4(
            module.weight,
            keep_mask,
        )

        zeros = int(
            (module.weight == 0)
            .sum()
            .item()
        )

        newly_pruned = int(
            ((weight != 0) & ~keep_mask)
            .sum()
            .item()
        )

        # The mask is returned to the caller; everything else can go.
        del corrected
        del inverse
        del weight

        return (
            keep_mask,
            zeros,
            newly_pruned,
        )

    @staticmethod
    def _validate_2_4(
        weight: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> None:
        """Validate exact 2:4 structure."""

        grouped_mask = keep_mask.reshape(
            keep_mask.shape[0],
            -1,
            4,
        )

        if not torch.all(
            grouped_mask.sum(dim=2) == 2
        ):
            raise AssertionError(
                "SparseGPT mask does not satisfy 2:4 structure"
            )

        grouped_nonzero = weight.ne(0).reshape(
            weight.shape[0],
            -1,
            4,
        )

        if not torch.all(
            grouped_nonzero.sum(dim=2) == 2
        ):
            raise AssertionError(
                "SparseGPT weights do not satisfy 2:4 structure"
            )


def _input_device(
    model: torch.nn.Module,
) -> torch.device:
    """Return the device on which model inputs should initially be placed."""

    get_input_embeddings = getattr(
        model,
        "get_input_embeddings",
        None,
    )

    if callable(get_input_embeddings):
        embeddings = get_input_embeddings()

        if (
            embeddings is not None
            and hasattr(embeddings, "weight")
        ):
            return embeddings.weight.device

    return next(model.parameters()).device