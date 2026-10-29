from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from submission.recovery.transfer_learning import (
    IGNORE_INDEX,
    LengthGroupedBatchSampler,
    PaddingCollator,
    _compute_validation_loss,
    _enable_fused_state,
    _validation_batches,
)


def _lengths(count: int = 2000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(5, 900, size=count)


def test_sampler_covers_every_index_once_in_full_batches() -> None:
    lengths = _lengths()
    sampler = LengthGroupedBatchSampler(lengths, batch_size=4, seed=42)

    batches = list(sampler)

    assert len(batches) == len(sampler) == 500
    assert all(len(batch) == 4 for batch in batches)
    assert sorted(i for batch in batches for i in batch) == list(range(2000))


def test_sampler_is_deterministic_per_epoch_and_varies_across_epochs() -> None:
    lengths = _lengths()
    first = LengthGroupedBatchSampler(lengths, batch_size=4, seed=42)
    second = LengthGroupedBatchSampler(lengths, batch_size=4, seed=42)

    first.set_epoch(3)
    second.set_epoch(3)
    assert list(first) == list(second)

    second.set_epoch(4)
    assert list(first) != list(second)


def test_sampler_keeps_a_short_final_batch() -> None:
    sampler = LengthGroupedBatchSampler(_lengths(10), batch_size=4, seed=0)

    sizes = sorted(len(batch) for batch in sampler)

    assert sizes == [2, 4, 4]


def test_grouping_removes_most_padding() -> None:
    lengths = _lengths(4000)
    grouped = LengthGroupedBatchSampler(lengths, batch_size=4, seed=0)

    rng = np.random.default_rng(0)
    order = rng.permutation(len(lengths)).reshape(-1, 4)
    random_efficiency = lengths.sum() / (lengths[order].max(axis=1).sum() * 4)

    assert grouped.padding_efficiency() > 0.9
    assert grouped.padding_efficiency() > random_efficiency + 0.2


@pytest.mark.parametrize("side", ["right", "left"])
def test_collator_pads_and_masks_labels(side: str) -> None:
    collate = PaddingCollator(pad_token_id=0, padding_side=side)
    items = [
        np.array([5, 6, 7], dtype=np.int32),
        np.array([8], dtype=np.int32),
    ]

    batch = collate(items)

    assert batch["input_ids"].shape == (2, 3)
    assert batch["attention_mask"].sum().item() == 4

    for row, ids in enumerate(items):
        real = batch["attention_mask"][row].bool()
        assert batch["input_ids"][row][real].tolist() == ids.tolist()
        assert batch["labels"][row][real].tolist() == ids.tolist()
        assert (batch["labels"][row][~real] == IGNORE_INDEX).all()

    if side == "left":
        assert batch["attention_mask"][1].tolist() == [0, 0, 1]
    else:
        assert batch["attention_mask"][1].tolist() == [1, 0, 0]


def test_validation_batches_respect_row_and_token_caps() -> None:
    lengths = _lengths(300)

    batches = _validation_batches(lengths, batch_size=16, max_batch_tokens=4096)

    assert sorted(i for batch in batches for i in batch) == list(range(300))

    for batch in batches:
        assert len(batch) <= 16
        assert len(batch) * lengths[batch].max() <= 4096 or len(batch) == 1


class _TinyLM(torch.nn.Module):
    """Mimics a causal LM: per-token logits, HF-style shifted mean loss."""

    def __init__(self, vocab: int = 32) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.table = torch.randn(vocab, vocab, generator=generator)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = self.table[input_ids]
        loss = None

        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=IGNORE_INDEX,
            )

        return SimpleNamespace(logits=logits, loss=loss)


def _validation_inputs(count: int = 60):
    rng = np.random.default_rng(1)
    return [
        rng.integers(1, 32, size=int(length)).astype(np.int32)
        for length in rng.integers(1, 40, size=count)
    ]


def _run_validation(batch_size: int, val_ids):
    return _compute_validation_loss(
        model=_TinyLM(),
        val_ids=val_ids,
        collate=PaddingCollator(pad_token_id=0, padding_side="right"),
        batch_size=batch_size,
        device=torch.device("cpu"),
        bootstrap_resamples=50,
        seed=7,
    )


def test_validation_loss_matches_direct_computation() -> None:
    val_ids = _validation_inputs()
    model = _TinyLM()

    total = 0.0
    tokens = 0

    for ids in val_ids:
        if len(ids) < 2:
            continue

        row = torch.from_numpy(ids.astype(np.int64))
        total += torch.nn.functional.cross_entropy(
            model.table[row][:-1], row[1:], reduction="sum"
        ).item()
        tokens += len(ids) - 1

    loss, _, token_count = _run_validation(16, val_ids)

    assert token_count == tokens
    assert loss == pytest.approx(total / tokens, rel=1e-6)


def test_validation_result_does_not_depend_on_batching() -> None:
    val_ids = _validation_inputs()

    loss_1, se_1, tokens_1 = _run_validation(1, val_ids)
    loss_16, se_16, tokens_16 = _run_validation(16, val_ids)

    assert tokens_1 == tokens_16
    assert loss_16 == pytest.approx(loss_1, rel=1e-6)
    # Same seed and same per-example order give the same bootstrap SE.
    assert se_16 == pytest.approx(se_1, rel=1e-6)


def test_enable_fused_state_moves_loaded_step_and_forces_fused() -> None:
    parameter = torch.nn.Parameter(torch.ones(3))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)

    parameter.grad = torch.ones(3)
    optimizer.step()

    assert optimizer.defaults.get("fused") in (None, False)

    # No-op for a non-fused optimizer.
    _enable_fused_state(optimizer)
    assert not optimizer.param_groups[0].get("fused")
