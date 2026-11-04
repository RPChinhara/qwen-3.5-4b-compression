from __future__ import annotations

import json

import pytest
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from submission.compression.embedding import TENSOR_NAME
from submission.compression.lowbit import (
    LowBitWeight,
    code_range,
    dequantize_codes,
    initial_scales,
    pack_codes,
    quantize_codes,
    unpack_codes,
)
from submission.compression.vocab_embedding import (
    WEIGHTS_FILENAME,
    pack_low_bit_checkpoint,
    unpack_vocab_checkpoint,
)
from submission.compression.logit_sharpen import sharpen_checkpoint, sharpened
from submission.recovery.qat import install_fake_quantization, scheduled_bits, set_low_bits


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("shape", [(3, 8), (5, 7)])
def test_pack_round_trip(bits, shape):
    low, high = code_range(bits)
    codes = torch.randint(low, high + 1, shape).to(torch.int8)

    assert torch.equal(unpack_codes(pack_codes(codes, bits), shape, bits), codes)


def test_two_bit_packing_stores_four_codes_per_byte():
    assert pack_codes(torch.zeros(4, 8, dtype=torch.int8), 2).numel() == 8


def test_scale_factor_one_matches_gptq_grid():
    weight = torch.tensor([[0.3, -0.08, 0.05, 0.2]])

    scales = initial_scales(weight, 2, 4, 1.0)

    assert scales.item() == pytest.approx(0.2, rel=1e-3)
    assert quantize_codes(weight, scales, 2, 4).tolist() == [[1, 0, 0, 1]]


def test_scales_survive_float16_storage():
    scales = initial_scales(torch.randn(4, 16), 2, 8, 0.8)

    assert torch.equal(scales.to(torch.float16).to(torch.float32), scales)


def test_fake_quantization_trains_float32_and_shows_stored_weight():
    module = nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
    start = module.weight.detach().float().clone()

    scales = install_fake_quantization(
        {"layer": module},
        bits=2,
        group_size=4,
        scale_factor=1.0,
    )[0]["layer"]

    original = module.parametrizations.weight.original
    assert original.dtype == torch.float32
    assert torch.equal(original, start)
    assert module.weight.dtype == torch.bfloat16

    codes = quantize_codes(original, scales, 2, 4)
    assert torch.equal(module.weight, dequantize_codes(codes, scales.to(torch.float16), 4))

    module(torch.ones(1, 8, dtype=torch.bfloat16)).sum().backward()
    assert original.grad is not None
    assert original.grad.count_nonzero() > 0


def test_low_bit_checkpoint_restores_the_trained_weights(tmp_path):
    keep_file = tmp_path / "keep.json"
    keep_file.write_text(json.dumps([1, 3]), encoding="utf-8")

    weight = torch.randn(4, 16)
    scales = initial_scales(weight, 2, 8, 1.0)
    codes = quantize_codes(weight, scales, 2, 8)
    expected = dequantize_codes(codes, scales.to(torch.float16), 8)

    embedding = torch.randn(10, 8).to(torch.bfloat16)
    norm = torch.randn(4).to(torch.bfloat16)

    pack_low_bit_checkpoint(
        tmp_path / "packed",
        {
            TENSOR_NAME: embedding,
            "lm_head.weight": embedding,
            "model.layers.0.proj.weight": weight.to(torch.bfloat16),
            "model.norm.weight": norm,
        },
        {
            "model.layers.0.proj.weight": LowBitWeight(
                codes=codes,
                scales=scales.to(torch.float16),
            )
        },
        keep_file,
        bits=2,
        group_size=8,
    )

    assert unpack_vocab_checkpoint(tmp_path / "packed", tmp_path / "plain")

    restored = load_file(tmp_path / "plain" / WEIGHTS_FILENAME)

    assert set(restored) == {
        TENSOR_NAME,
        "model.layers.0.proj.weight",
        "model.norm.weight",
    }
    assert torch.equal(restored["model.layers.0.proj.weight"], expected)
    assert torch.equal(restored["model.norm.weight"], norm)
    assert restored[TENSOR_NAME][[0, 2]].count_nonzero() == 0


def test_sharpened_norm_scales_one_plus_weight():
    weight = torch.tensor([-0.29, 0.0, 2.2, 3.7])

    assert torch.allclose(1 + sharpened(weight, 2.0), 2 * (1 + weight))


def test_sharpen_checkpoint_changes_only_the_norm_across_shards(tmp_path):
    norm = torch.tensor([-0.25, 0.0, 1.5], dtype=torch.bfloat16)
    other = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    save_file({"model.layers.0.weight": other}, tmp_path / "model-00001-of-00002.safetensors")
    save_file({"model.language_model.norm.weight": norm}, tmp_path / "model-00002-of-00002.safetensors")

    key = sharpen_checkpoint(tmp_path, 3.0)

    assert key == "model.language_model.norm.weight"
    assert torch.equal(load_file(tmp_path / "model-00001-of-00002.safetensors")["model.layers.0.weight"], other)
    assert torch.equal(load_file(tmp_path / "model-00002-of-00002.safetensors")[key], sharpened(norm, 3.0))


def test_init_file_sets_weights_scales_and_bits():
    module = nn.Linear(8, 2, bias=False, dtype=torch.bfloat16)
    weight = torch.tensor([[0.2, -0.4, 0.2, 0.0, 0.1, 0.1, -0.2, 0.0]] * 2)
    init = {
        "layer.weight": weight,
        "layer.scales": torch.full((2, 2), 0.1).to(torch.float16).float(),
        "layer.bits": torch.tensor([4]),
    }

    scales, layer_bits, _ = install_fake_quantization(
        {"layer": module},
        bits=2,
        group_size=4,
        scale_factor=1.0,
        init=init,
    )

    assert layer_bits == {"layer": 4}
    assert torch.equal(scales["layer"], init["layer.scales"])
    assert torch.equal(module.parametrizations.weight.original, weight)
    assert (module.weight.float() - weight).abs().max() < 0.01


def test_scheduled_bits_uses_the_last_started_stage():
    schedule = ((0, 4), (300, 3), (600, 2))

    assert [scheduled_bits(schedule, step) for step in (0, 299, 300, 599, 600, 1500)] == [4, 4, 3, 3, 2, 2]


def test_set_low_bits_steps_down_only_scheduled_layers():
    torch.manual_seed(0)
    modules = {
        name: nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
        for name in ("kept", "scheduled")
    }
    scales, layer_bits, _ = install_fake_quantization(
        modules,
        bits=4,
        group_size=4,
        scale_factor=1.0,
        learn_scales=True,
        high_bit_layers=frozenset({"kept"}),
        high_bits=4,
    )
    optimizer = torch.optim.AdamW(list(scales.values()), lr=1e-3)
    sum(module.weight.float().sum() for module in modules.values()).backward()
    optimizer.step()
    kept = scales["kept"].detach().clone()

    set_low_bits(
        modules,
        scales,
        layer_bits,
        names=["scheduled"],
        to_bits=2,
        group_size=4,
        scale_factor=1.0,
        optimizer=optimizer,
    )

    assert layer_bits == {"kept": 4, "scheduled": 2}
    assert torch.equal(scales["kept"], kept)
    assert scales["scheduled"] not in optimizer.state
    assert scales["kept"] in optimizer.state

    weight = modules["scheduled"].parametrizations.weight.original
    expanded = scales["scheduled"].detach().repeat_interleave(4, dim=1)
    codes = (modules["scheduled"].weight.float() / expanded).round()
    assert torch.equal(scales["scheduled"], initial_scales(weight.detach(), 2, 4, 1.0))
    assert codes.min() >= -2 and codes.max() <= 1


def test_learned_scales_receive_gradients_from_their_codes():
    module = nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[0.1, 0.1, -0.1, -0.1]], dtype=torch.bfloat16))

    scales, _, _ = install_fake_quantization(
        {"layer": module},
        bits=2,
        group_size=4,
        scale_factor=1.0,
        learn_scales=True,
    )

    assert isinstance(scales["layer"], nn.Parameter)
    module.weight.float().sum().backward()

    assert scales["layer"].grad is not None
    assert module.parametrizations.weight.original.grad is not None


def test_mixed_bit_checkpoint_round_trip(tmp_path):
    keep = tmp_path / "keep.json"
    keep.write_text(json.dumps([0, 1]))
    low = torch.randint(-2, 2, (3, 8)).to(torch.int8)
    high = torch.randint(-8, 8, (3, 8)).to(torch.int8)
    scales = torch.full((3, 2), 0.25, dtype=torch.float16)
    weights = {
        "low.weight": LowBitWeight(low, scales, bits=2),
        "high.weight": LowBitWeight(high, scales.clone(), bits=4),
    }

    pack_low_bit_checkpoint(
        tmp_path / "packed",
        {TENSOR_NAME: torch.ones(4, 2, dtype=torch.bfloat16)},
        weights,
        keep,
        bits=2,
        group_size=4,
    )
    assert unpack_vocab_checkpoint(tmp_path / "packed", tmp_path / "out")

    restored = load_file(tmp_path / "out" / WEIGHTS_FILENAME)
    for name, weight in weights.items():
        assert torch.equal(restored[name], dequantize_codes(weight.codes, scales, 4))
