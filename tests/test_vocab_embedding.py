from __future__ import annotations

import json

import pytest
from safetensors.torch import load_file, save_file
import torch

from measure_checkpoint_bits import measure_bits
from submission.compression.code_rounding import round_checkpoint
from submission.compression.embedding import TENSOR_NAME
from submission.compression.vocab_embedding import (
    CZIP_FILENAME,
    WEIGHTS_FILENAME,
    pack_vocab_checkpoint,
    unpack_vocab_checkpoint,
)


def _checkpoint(directory):
    torch.manual_seed(0)
    state_dict = {
        TENSOR_NAME: torch.randn(100, 16).to(torch.bfloat16),
        "model.layers.0.weight": torch.randn(4, 4).to(torch.bfloat16),
    }
    save_file(state_dict, directory / WEIGHTS_FILENAME, metadata={"format": "pt"})
    (directory / "config.json").write_text("{}", encoding="utf-8")
    return state_dict


def test_round_trip_keeps_listed_rows_and_zeroes_the_rest(tmp_path):
    packed = tmp_path / "packed"
    packed.mkdir()
    original = _checkpoint(packed)
    keep_file = tmp_path / "keep.json"
    keep = [7, 3, 42, 3]
    keep_file.write_text(json.dumps(keep), encoding="utf-8")

    pack_vocab_checkpoint(packed, keep_file)
    assert not (packed / WEIGHTS_FILENAME).exists()
    assert (packed / CZIP_FILENAME).is_file()

    restored = tmp_path / "restored"
    unpack_vocab_checkpoint(packed, restored)
    state_dict = load_file(restored / WEIGHTS_FILENAME)

    assert (restored / "config.json").is_file()
    assert not list(restored.glob("*.tmp"))
    assert set(state_dict) == set(original)
    assert torch.equal(state_dict["model.layers.0.weight"], original["model.layers.0.weight"])

    weight = state_dict[TENSOR_NAME]
    assert weight.dtype == torch.bfloat16
    assert weight.shape == original[TENSOR_NAME].shape

    ids = sorted(set(keep))
    assert torch.allclose(
        weight[ids].float(),
        original[TENSOR_NAME][ids].float(),
        atol=0.03,
    )
    dropped = torch.ones(100, dtype=torch.bool)
    dropped[ids] = False
    assert weight[dropped].count_nonzero() == 0


def test_course_measure_counts_czip_bytes(tmp_path):
    packed = tmp_path / "packed"
    packed.mkdir()
    _checkpoint(packed)
    keep_file = tmp_path / "keep.json"
    keep_file.write_text("[1, 2]", encoding="utf-8")

    pack_vocab_checkpoint(packed, keep_file)
    result = measure_bits(packed)

    assert result["source"] == "czip_compressed"
    assert 0 < result["total_bytes"] < (packed / CZIP_FILENAME).stat().st_size


def test_code_rounding_touches_only_matching_tensors_in_every_shard(tmp_path):
    codes = torch.arange(256, dtype=torch.uint8)
    other = torch.arange(256, dtype=torch.uint8)
    for index in (1, 2):
        save_file(
            {
                f"layers.{index}.mlp.gate_proj.qweight": codes.clone(),
                f"layers.{index}.mlp.up_proj.qweight": other.clone(),
            },
            tmp_path / f"model-0000{index}.safetensors",
        )

    assert round_checkpoint(tmp_path, "mlp.gate_proj.qweight") == 2

    for index in (1, 2):
        state_dict = load_file(tmp_path / f"model-0000{index}.safetensors")
        rounded = state_dict[f"layers.{index}.mlp.gate_proj.qweight"]
        assert torch.equal(rounded[rounded % 2 == 1], torch.empty(0, dtype=torch.uint8))
        assert (rounded.int() - codes.int()).abs().max() == 1
        assert torch.equal(state_dict[f"layers.{index}.mlp.up_proj.qweight"], other)


def test_code_rounding_fails_when_nothing_matches(tmp_path):
    save_file({"weight": torch.zeros(4, dtype=torch.uint8)}, tmp_path / "model.safetensors")

    with pytest.raises(ValueError):
        round_checkpoint(tmp_path, "mlp.gate_proj.qweight")
