from __future__ import annotations

import json
from pathlib import Path

from gptqmodel import GPTQModel
from gptqmodel.quantization import FORMAT, QuantizeConfig
import torch
from transformers import AutoTokenizer
from gptqmodel.utils.backend import BACKEND
import torch.nn as nn
from gptqmodel.nn_modules.qlinear.torch import TorchLinear

from ..calibration.dataset import load_calibration_dataset
from .utils import ProjectSettings


def quantize_model(
    model_path: str | Path,
    output_directory: str | Path,
    settings: ProjectSettings,
) -> None:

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
            return_tensors=None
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
        device="cpu",
        offload_to_disk=True,
        calibration_data_device="cpu",
        auto_forward_data_parallel=False,
        pack_dtype=torch.int32,
        pack_impl="cpu",
    )

    model = GPTQModel.load(
        str(model_path),
        quantize_config=quant_config,
        trust_remote_code=settings.model.trust_remote_code,
    )

    model.quantize(
        calibration=calibration,
        tokenizer=tokenizer,
        batch_size=1,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    output_directory = Path(output_directory)
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save(
        str(output_directory),
    )

    config = json.loads(
        (Path(output_directory) / "config.json").read_text()
    )

    quantization = config["quantization_config"]

    format_name = (
        quantization.get("format")
        or quantization.get("checkpoint_format")
    )

    assert (
        format_name == FORMAT.GPTQ_V2.value
    ), (
        f"Expected {FORMAT.GPTQ_V2.value}, found {format_name!r}"
    )


def load_quantized_model(
    checkpoint_directory: str | Path,
    settings: ProjectSettings,
):

    backend = getattr(
        BACKEND,
        settings.gptq.backend.upper(),
    )

    quant_config = QuantizeConfig(
        bits=settings.gptq.bits,
        group_size=settings.gptq.group_size,
        format=FORMAT.GPTQ_V2,
    )

    return GPTQModel.load(
        str(checkpoint_directory),
        quantize_config=quant_config,
        backend=backend,
        trust_remote_code=settings.model.trust_remote_code,
    )

def dequantize_to_bf16(
    model,
):

    named = dict(model.model.named_modules())

    for name, module in list(model.model.named_modules()):

        if not isinstance(module, TorchLinear):
            continue

        weight = (
            module.dequantize_weight()
            .T
            .detach()
            .to(device="cpu", dtype=torch.bfloat16)
        )

        linear = nn.Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
        )

        linear.weight.data.copy_(weight)

        if module.bias is not None:
            linear.bias.data.copy_(
                module.bias.to(device="cpu", dtype=torch.bfloat16)
            )

        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(named[parent], child, linear)
        else:
            setattr(model.model, name, linear)

    return model.model
