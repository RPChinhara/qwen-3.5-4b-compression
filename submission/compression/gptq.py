"""GPTQ compression and BF16 restoration for Hugging Face checkpoints."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import os
import random
import re
import tempfile
import threading
import warnings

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

from ..calibration.dataset import (
    load_calibration_dataset,
    load_chat_calibration_texts,
)
from .utils import ProjectSettings


def repair_triton_autotuners() -> int:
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


def high_bit_overrides(settings: ProjectSettings) -> dict | None:
    """GPTQ ``dynamic`` rules for the layers kept at ``gptq.high_bits``."""
    if not settings.gptq.high_bits_file:
        return None

    path = settings.project_root / settings.gptq.high_bits_file
    layers = json.loads(path.read_text(encoding="utf-8"))

    return {
        f"+:{re.escape(layer)}$": {"bits": settings.gptq.high_bits}
        for layer in layers
    }


def transcript_calibration_ids(
    settings: ProjectSettings,
    tokenizer,
) -> list[list[int]]:
    """Token ids of the model's own transcripts, cut to ``max_length``."""
    from ..recovery.transfer_learning import load_transcripts, tokenize_transcript

    calibration = settings.calibration
    rows = load_transcripts(settings.project_root / calibration.transcripts_file)
    random.Random(calibration.seed).shuffle(rows)

    return [
        tokenize_transcript(
            row,
            tokenizer,
            calibration.chat_instruction,
        ).input_ids[:calibration.max_length].tolist()
        for row in rows[:calibration.samples]
    ]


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

    if settings.calibration.transcripts_file:
        calibration = transcript_calibration_ids(settings, tokenizer)
    else:
        if settings.calibration.chat_instruction:
            samples = load_chat_calibration_texts(
                settings.calibration,
                tokenizer,
            )
        else:
            samples = load_calibration_dataset(
                settings.calibration,
            ).samples

        calibration = [
            tokenizer(
                sample,
                truncation=True,
                max_length=settings.calibration.max_length,
                return_tensors=None,
            )["input_ids"]
            for sample in samples
        ]

    quant_config = QuantizeConfig(
        bits=settings.gptq.bits,
        group_size=settings.gptq.group_size,
        dynamic=high_bit_overrides(settings),
        act_group_aware=settings.gptq.act_group_aware,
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

    repair_triton_autotuners()

    model.quantize(
        calibration=calibration,
        tokenizer=tokenizer,
        batch_size=1,
    )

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
        dynamic=high_bit_overrides(settings),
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