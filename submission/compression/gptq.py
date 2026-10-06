"""GPTQ compression and BF16 restoration for Hugging Face checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
import os
import tempfile
import types

# GPTQModel imports tokenicer, which initializes the HF cache.
# The evaluator may provide an unwritable HF_HOME, so use a
# writable machine-local temporary directory.
_HF_HOME = Path(tempfile.gettempdir()) / "qwen_compression_hf"
_HF_HOME.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(_HF_HOME)
os.environ["HF_HUB_CACHE"] = str(_HF_HOME / "hub")

import torch
import torch.nn as nn
from transformers import AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

from ..calibration.dataset import load_calibration_dataset
from .utils import ProjectSettings

def _patch_one_qwen35_attention(module):
    module._original_gptq_forward = module.forward
    original_forward = module.forward

    def patched_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values=None,
        **kwargs,
    ):
        if attention_mask is not None and attention_mask.dim() == 2:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=kwargs.get("position_ids"),
                layer_idx=getattr(self, "layer_idx", None),
            )

        return original_forward(
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=past_key_values,
            **kwargs,
        )

    module.forward = types.MethodType(patched_forward, module)


def patch_qwen35_gptq_attention(model):
    patched = 0

    for module in model.model.modules():
        if isinstance(module, Qwen3_5Attention):
            _patch_one_qwen35_attention(module)
            patched += 1

    print(f"[GPTQ] Patched {patched} Qwen3.5 full-attention modules")


def restore_qwen35_attention(model):
    restored = 0

    for module in model.model.modules():
        if isinstance(module, Qwen3_5Attention):
            original_forward = getattr(module, "_original_gptq_forward", None)

            if original_forward is not None:
                module.forward = original_forward
                del module._original_gptq_forward
                restored += 1

    print(f"[GPTQ] Restored {restored} Qwen3.5 full-attention modules")

def quantize_model(
    model_path: str | Path,
    output_directory: str | Path | None,
    settings: ProjectSettings,
):
    from gptqmodel import GPTQModel
    from gptqmodel.quantization import FORMAT, QuantizeConfig
    """Quantize a Hugging Face model with GPTQ.

    Returns the GPTQModel instead of serializing it so that the caller
    can perform sparsity-aware serialization.
    """

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=settings.model.trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_calibration_dataset(
        settings.calibration,
    )

    calibration = [
        tokenizer(
            sample,
            truncation=True,
            max_length=settings.calibration.max_length,
            return_tensors=None,
        )["input_ids"]
        for sample in dataset.samples
    ]

    quant_config = QuantizeConfig(
        bits=settings.gptq.bits,
        group_size=settings.gptq.group_size,
        format=FORMAT.GPTQ_V2,
        sym=True,
        true_sequential=True,
        lm_head=False,
        device=device,
        offload_to_disk=False,
        calibration_data_device=device,
        auto_forward_data_parallel=False,
    )

    model = GPTQModel.load(
        str(model_path),
        quantize_config=quant_config,
        trust_remote_code=settings.model.trust_remote_code,
        attn_implementation="eager",
    )

    patch_qwen35_gptq_attention(model)

    try:
        model.quantize(
            calibration=calibration,
            tokenizer=tokenizer,
            batch_size=32,
        )
    finally:
        restore_qwen35_attention(model)

    # Optional compatibility path. Normally the recipe will NOT use this.
    if output_directory is not None:
        output_directory = Path(output_directory)
        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        model.save(str(output_directory))

        config_path = output_directory / "config.json"
        config = json.loads(config_path.read_text())
        quantization = config["quantization_config"]

        format_name = (
            quantization.get("format")
            or quantization.get("checkpoint_format")
        )

        if format_name != FORMAT.GPTQ_V2.value:
            raise RuntimeError(
                f"Expected GPTQ format {FORMAT.GPTQ_V2.value!r}, "
                f"found {format_name!r}"
            )

    return model


def load_quantized_model(
    checkpoint_directory: str | Path,
    settings: ProjectSettings,
):
    """Load a standard GPTQ_V2 checkpoint."""
    from gptqmodel import GPTQModel
    from gptqmodel.quantization import FORMAT, QuantizeConfig
    from gptqmodel.utils.backend import BACKEND

    quant_config = QuantizeConfig(
        bits=settings.gptq.bits,
        group_size=settings.gptq.group_size,
        format=FORMAT.GPTQ_V2,
    )

    return GPTQModel.load(
        str(checkpoint_directory),
        quantize_config=quant_config,
        backend=BACKEND.GPTQ_TORCH,
        trust_remote_code=settings.model.trust_remote_code,
    )


def dequantize_to_bf16(
    model: torch.nn.Module,
) -> torch.nn.Module:
    """Replace GPTQ TorchLinear modules with dense BF16 nn.Linear modules."""
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    named = dict(model.named_modules())

    for name, module in list(model.named_modules()):

        if isinstance(module, BaseQuantLinear) and not isinstance(
            module,
            TorchLinear,
        ):
            raise ValueError(
                "Only models loaded with "
                "backend=BACKEND.GPTQ_TORCH are supported "
                "for dequantization."
            )

        if not isinstance(module, TorchLinear):
            continue

        weight = (
            module.dequantize_weight()
            .T
            .detach()
            .to(
                device="cpu",
                dtype=torch.bfloat16,
            )
        )

        new_module = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
        )

        new_module.weight = nn.Parameter(weight)

        if module.bias is not None:
            new_module.bias = nn.Parameter(
                module.bias.detach().to(
                    device="cpu",
                    dtype=torch.bfloat16,
                )
            )

        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            setattr(
                named[parent_name],
                child_name,
                new_module,
            )
        else:
            setattr(
                model,
                name,
                new_module,
            )

        named[name] = new_module

    if hasattr(model, "config") and hasattr(
        model.config,
        "quantization_config",
    ):
        delattr(
            model.config,
            "quantization_config",
        )

    remaining = [
        name
        for name, module in model.named_modules()
        if isinstance(module, TorchLinear)
    ]

    if remaining:
        raise RuntimeError(
            "GPTQ modules remain after dequantization: "
            f"{remaining}"
        )

    return model