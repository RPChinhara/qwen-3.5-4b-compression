"""SparseGPT 2:4 structured pruning."""

from __future__ import annotations

import sys
from typing import Any

import torch
import torch.nn as nn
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


class SparseGPTPruningStage(CompressionStage):
    """Apply SparseGPT-style 2:4 structured pruning."""

    def apply(self, context: CompressionContext) -> None:
        settings = context.settings

        if settings.pruning.pattern != "2:4":
            raise ValueError(
                "SparseGPT pruning requires pattern='2:4', "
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
                desc="SparseGPT 2:4 pruning",
                unit="layer",
                disable=not sys.stderr.isatty(),
            ):
                LOGGER.info("[SparseGPT] Collecting Hessian: %s", name)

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
                    blocksize=128,
                    percdamp=0.01,
                )

                masks[f"{name}.weight"] = keep_mask.cpu()

                parameter_count = module.weight.numel()

                prunable_parameters += parameter_count
                zero_parameters += zeros
                newly_pruned_parameters += newly_pruned

                LOGGER.info(
                    "[SparseGPT] %s: %.2f%% zeros",
                    name,
                    100.0 * zeros / parameter_count,
                )

                del hessian

                if torch.cuda.is_available():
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

    @staticmethod
    def _is_eligible(
        name: str,
        module: nn.Module,
    ) -> bool:
        if not isinstance(module, nn.Linear):
            return False

        # Do not prune the output projection.
        if name == "lm_head" or name.endswith(".lm_head"):
            return False

        # SparseGPT 2:4 operates over groups of four input columns.
        return (
            module.weight.ndim == 2
            and module.weight.shape[1] % 4 == 0
        )

    @torch.inference_mode()
    def _collect_hessian(
        self,
        *,
        model: nn.Module,
        module: nn.Linear,
        tokenizer: Any,
        samples: tuple[str, ...],
        max_length: int,
        input_device: torch.device,
    ) -> torch.Tensor:
        """
        Collect H = X^T X / N for one layer.

        Only the Hessian for the current layer is kept, avoiding
        simultaneous Hessians for the entire model.
        """
        columns = module.weight.shape[1]

        hessian = torch.zeros(
            (columns, columns),
            device=module.weight.device,
            dtype=torch.float32,
        )

        nsamples = 0

        def hook(
            _module: nn.Module,
            inputs: tuple[object, ...],
            _output: object,
        ) -> None:
            nonlocal nsamples

            inp = next(
                (
                    value
                    for value in inputs
                    if isinstance(value, torch.Tensor)
                ),
                None,
            )

            if inp is None or inp.numel() == 0:
                return

            if inp.ndim == 1:
                inp = inp.unsqueeze(0)

            if inp.ndim == 3:
                inp = inp.reshape(-1, inp.shape[-1])
            elif inp.ndim > 3:
                inp = inp.reshape(-1, inp.shape[-1])

            inp = inp.detach().to(
                device=hessian.device,
                dtype=torch.float32,
            )

            batch_samples = inp.shape[0]

            if batch_samples == 0:
                return

            # Same running-average formulation used by SparseGPT.
            if nsamples > 0:
                hessian.mul_(
                    nsamples / (nsamples + batch_samples)
                )

            nsamples += batch_samples

            inp = inp * (2.0 / nsamples) ** 0.5

            hessian.addmm_(
                inp.T,
                inp,
            )

        handle = module.register_forward_hook(hook)

        try:
            for sample in samples:
                encoded = tokenizer(
                    sample,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                )

                encoded = {
                    key: value.to(input_device)
                    for key, value in encoded.items()
                }

                model(**encoded)

        finally:
            handle.remove()

        if nsamples == 0:
            raise RuntimeError(
                "SparseGPT collected no activations for "
                f"layer {module}"
            )

        return hessian

    @torch.no_grad()
    def _prune_linear(
        self,
        module: nn.Linear,
        hessian: torch.Tensor,
        *,
        blocksize: int,
        percdamp: float,
    ) -> tuple[torch.Tensor, int, int]:
        """
        SparseGPT pruning with exact 2:4 structured sparsity.

        This follows the original SparseGPT Cholesky/error-propagation
        procedure rather than using the raw inverse Hessian directly.
        """
        hessian = hessian.clone()

        device = module.weight.device

        weight_before = module.weight.detach()

        # Work in FP32 for Hessian calculations and pruning.
        weight = weight_before.float().clone()

        rows, columns = weight.shape

        # Handle dead Hessian dimensions.
        diagonal_h = torch.diag(hessian)

        dead = diagonal_h == 0

        if torch.any(dead):
            hessian[dead, dead] = 1.0
            weight[:, dead] = 0.0

        # Damping.
        damp = (
            percdamp
            * torch.mean(torch.diag(hessian))
        )

        if not torch.isfinite(damp) or damp <= 0:
            damp = hessian.new_tensor(1e-6)

        diag = torch.arange(
            columns,
            device=device,
        )

        hessian[diag, diag] += damp

        # SparseGPT does not use inv(H) directly.
        #
        # H
        #  -> Cholesky(H)
        #  -> H^-1
        #  -> Cholesky(H^-1)
        #
        # The resulting upper triangular matrix is used for
        # sequential error compensation.
        chol = torch.linalg.cholesky(hessian)

        hessian_inv = torch.cholesky_inverse(chol)

        h_inv = torch.linalg.cholesky(
            hessian_inv,
            upper=True,
        )

        del hessian
        del chol
        del hessian_inv

        keep_mask = torch.zeros(
            (rows, columns),
            dtype=torch.bool,
            device=device,
        )

        # Process columns in manageable blocks.
        for start in range(0, columns, blocksize):
            end = min(start + blocksize, columns)

            count = end - start

            weight_block = weight[:, start:end].clone()

            q_block = torch.zeros_like(weight_block)
            error_block = torch.zeros_like(weight_block)

            h_inv_block = h_inv[
                start:end,
                start:end,
            ]

            # Select exactly two weights to remove in every
            # four-column group.
            for local_column in range(count):
                global_column = start + local_column

                weight_column = weight_block[:, local_column]
                diagonal = h_inv_block[
                    local_column,
                    local_column,
                ]

                # Start of each 4-column group.
                if global_column % 4 == 0:
                    group_end = min(
                        local_column + 4,
                        count,
                    )

                    # Normal Qwen linear dimensions are divisible by 4,
                    # so this should always contain four columns.
                    if group_end - local_column != 4:
                        raise RuntimeError(
                            "Incomplete 2:4 group encountered"
                        )

                    group_hessian_diag = torch.diag(
                        h_inv_block[
                            local_column:group_end,
                            local_column:group_end,
                        ]
                    )

                    scores = (
                        weight_block[
                            :,
                            local_column:group_end,
                        ].square()
                        / group_hessian_diag.square().clamp_min(
                            1e-12
                        ).unsqueeze(0)
                    )

                    # Remove the two smallest scores.
                    prune_indices = torch.topk(
                        scores,
                        k=2,
                        dim=1,
                        largest=False,
                    ).indices

                    keep_mask[
                        :,
                        start + local_column:(
                            start + group_end
                        ),
                    ].fill_(True)

                    keep_mask[
                        :,
                        start + local_column:(
                            start + group_end
                        ),
                    ].scatter_(
                        1,
                        prune_indices,
                        False,
                    )

                mask_column = ~keep_mask[
                    :,
                    global_column,
                ]

                original = weight_column.clone()

                quantized_or_pruned = original.clone()
                quantized_or_pruned[mask_column] = 0

                q_block[:, local_column] = quantized_or_pruned

                # SparseGPT error.
                error = (
                    original - quantized_or_pruned
                ) / diagonal.clamp_min(1e-12)

                error_block[:, local_column] = error

                # Propagate pruning error to the remaining columns
                # in the current block.
                if local_column + 1 < count:
                    weight_block[
                        :,
                        local_column + 1:,
                    ] -= (
                        error.unsqueeze(1)
                        * h_inv_block[
                            local_column,
                            local_column + 1:,
                        ].unsqueeze(0)
                    )

            # Commit current block.
            weight[
                :,
                start:end,
            ] = q_block

            # Propagate block error into future columns.
            if end < columns:
                weight[
                    :,
                    end:,
                ] -= error_block @ h_inv[
                    start:end,
                    end:,
                ]

            del weight_block
            del q_block
            del error_block

        # Enforce the exact sparse structure.
        weight.masked_fill_(~keep_mask, 0)

        module.weight.copy_(
            weight.to(
                dtype=weight_before.dtype,
            )
        )

        self._validate_2_4(
            module.weight,
            keep_mask,
        )

        zeros = int(
            (module.weight == 0).sum().item()
        )

        newly_pruned = int(
            (
                (weight_before != 0)
                & ~keep_mask
            ).sum().item()
        )

        del h_inv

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
        mask_groups = keep_mask.reshape(
            keep_mask.shape[0],
            -1,
            4,
        )

        if not torch.all(
            mask_groups.sum(dim=-1) == 2
        ):
            raise AssertionError(
                "SparseGPT mask violates 2:4 structure"
            )

        weight_groups = weight.ne(0).reshape(
            weight.shape[0],
            -1,
            4,
        )

        if not torch.all(
            weight_groups.sum(dim=-1) == 2
        ):
            raise AssertionError(
                "SparseGPT weights violate 2:4 structure"
            )


def _input_device(
    model: nn.Module,
) -> torch.device:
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