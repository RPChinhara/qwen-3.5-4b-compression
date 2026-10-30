from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from evaluation.evaluate_hmmt import MATH_INSTRUCTION, build_math_prompt
from submission.calibration.dataset import build_chat_prompt
from submission.recovery.transfer_learning import (
    TRAINER_STATE_FILE,
    TranscriptSample,
    TransferLearningStage,
    _enable_fused_state,
    _prepare_lora_model,
    build_samples,
    checkpoint_dirs,
    completion_loss,
    epoch_order,
    merge_adapter,
    select_loss_positions,
    tokenize_transcript,
    train_adapters,
)


SNAPSHOT = Path(
    "/home/rudrac/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/"
    "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
)
needs_tokenizer = pytest.mark.skipif(
    not SNAPSHOT.is_dir(),
    reason="Qwen3.5 tokenizer not cached",
)

ROWS = [
    {
        "problem": f"What is {number} + {number}?",
        "response": (
            f"Adding gives {2 * number}.\n</think>\n\n\\boxed{{{2 * number}}}"
        ),
    }
    for number in range(1, 7)
]


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(SNAPSHOT)


def _tiny_model(vocab_size: int) -> Qwen3_5ForCausalLM:
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(
        Qwen3_5TextConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=3,
            head_dim=16,
        )
    ).float()


def _settings(tmp_path: Path, **finetune: object) -> SimpleNamespace:
    transcripts = tmp_path / "train.jsonl"
    transcripts.write_text("\n".join(json.dumps(row) for row in ROWS))

    values = {
        "transcripts_file": "train.jsonl",
        "adapters_dir": "adapters",
        "adapter_path": "",
        "max_length": 2000,
        "loss_positions": 64,
        "gradient_accumulation": 2,
        "max_steps": 4,
        "save_every_steps": 2,
        "kd_weight": 1.0,
        "temperature": 1.0,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "checkpoint_layers": 0,
    }
    values.update(finetune)

    return SimpleNamespace(
        project_root=tmp_path,
        finetune=SimpleNamespace(**values),
        calibration=SimpleNamespace(chat_instruction=MATH_INSTRUCTION),
    )


def _adapter_weights(model) -> dict[str, torch.Tensor]:
    """Adapter tensors of a model ``train_adapters`` wrapped, under saved names."""
    return {
        "base_model.model." + name.replace(".default.", "."): parameter.detach()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }


def test_chat_prompt_matches_the_evaluator() -> None:
    assert build_chat_prompt(MATH_INSTRUCTION, " x ") == build_math_prompt(" x ")


@needs_tokenizer
def test_only_the_assistant_turn_is_trained_and_it_keeps_stop_tokens(tokenizer) -> None:
    sample = tokenize_transcript(ROWS[0], tokenizer, MATH_INSTRUCTION)
    ids = sample.input_ids.tolist()
    completion = ids[sample.prompt_length:]

    assert tokenizer.decode(ids[:sample.prompt_length]).endswith(
        "<|im_start|>assistant\n<think>\n"
    )
    assert tokenizer.convert_tokens_to_ids("</think>") in completion
    assert completion[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(completion) == ROWS[0]["response"] + "<|im_end|>"


@needs_tokenizer
def test_long_transcripts_are_skipped_not_truncated(tokenizer) -> None:
    lengths = [
        len(tokenize_transcript(row, tokenizer, MATH_INSTRUCTION).input_ids)
        for row in ROWS
    ]
    rows = [*ROWS, {"problem": "p", "response": "word " * 500}]

    samples = build_samples(rows, tokenizer, MATH_INSTRUCTION, max(lengths))

    assert [len(sample.input_ids) for sample in samples] == lengths

    with pytest.raises(ValueError, match="No transcript fits"):
        build_samples(rows, tokenizer, MATH_INSTRUCTION, 1)


def test_epoch_order_is_a_repeatable_permutation_that_changes_per_epoch() -> None:
    assert sorted(epoch_order(50, 3)) == list(range(50))
    assert epoch_order(50, 3) == epoch_order(50, 3)
    assert epoch_order(50, 3) != epoch_order(50, 4)


def _sample(length: int = 200, prompt: int = 50) -> TranscriptSample:
    ids = np.full(length, 5, dtype=np.int64)
    ids[120] = 7
    ids[-1] = 9
    return TranscriptSample(ids, prompt)


def test_short_transcripts_score_every_assistant_token() -> None:
    positions = select_loss_positions(_sample(), 1000, [7, 9], seed=0)

    assert positions.tolist() == list(range(49, 199))


def test_sampled_positions_are_capped_and_keep_the_stop_tokens() -> None:
    sample = _sample()
    positions = select_loss_positions(sample, 20, [7, 9], seed=0)

    assert len(positions) == 20
    assert len(set(positions.tolist())) == 20
    assert positions.tolist() == sorted(positions.tolist())
    assert positions.min() >= sample.prompt_length - 1
    assert positions.max() == len(sample.input_ids) - 2
    assert {7, 9} <= set(sample.input_ids[positions + 1].tolist())


def test_sampled_positions_repeat_for_a_seed_and_vary_across_seeds() -> None:
    first = select_loss_positions(_sample(), 20, [7, 9], seed=1)

    assert first.tolist() == select_loss_positions(_sample(), 20, [7, 9], seed=1).tolist()
    assert first.tolist() != select_loss_positions(_sample(), 20, [7, 9], seed=2).tolist()


def test_completion_loss_scores_the_targets() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 11)
    targets = torch.tensor([1, 2, 3, 4])

    total, cross_entropy, distillation = completion_loss(
        logits,
        logits.clone(),
        targets,
        kd_weight=1.0,
        temperature=1.0,
    )

    expected = torch.nn.functional.cross_entropy(logits, targets)

    assert cross_entropy.item() == pytest.approx(expected.item())
    assert distillation.item() == pytest.approx(0.0, abs=1e-6)
    assert total.item() == pytest.approx(expected.item())


def test_completion_loss_penalizes_moving_away_from_the_teacher() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 11)
    teacher = logits + torch.randn(4, 11)

    total, cross_entropy, distillation = completion_loss(
        logits,
        teacher,
        torch.tensor([1, 2, 3, 4]),
        kd_weight=0.5,
        temperature=1.0,
    )

    expected = torch.nn.functional.kl_div(
        torch.log_softmax(logits, dim=-1),
        torch.softmax(teacher, dim=-1),
        reduction="none",
    ).sum(-1).mean()

    assert distillation.item() == pytest.approx(expected.item())
    assert distillation.item() > 0
    assert total.item() == pytest.approx(
        cross_entropy.item() + 0.5 * distillation.item()
    )


def test_lora_wraps_both_attention_kinds_and_freezes_the_base() -> None:
    model, trainable = _prepare_lora_model(_tiny_model(64))

    names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    assert len(trainable) == len(names)
    assert all("lora_" in name for name in names)

    for module in ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "gate_proj"):
        assert any(f".{module}." in name for name in names), module


@needs_tokenizer
def test_training_lowers_the_loss_and_saves_each_checkpoint(tokenizer, tmp_path) -> None:
    settings = _settings(tmp_path, max_steps=8, save_every_steps=4, kd_weight=0.0)
    model = _tiny_model(len(tokenizer))
    sample = tokenize_transcript(ROWS[0], tokenizer, MATH_INSTRUCTION)

    def loss_of(network) -> float:
        ids = torch.from_numpy(sample.input_ids)[None]
        keep = len(sample.input_ids) - sample.prompt_length + 1
        network.eval()
        with torch.no_grad():
            logits = network(input_ids=ids, logits_to_keep=keep).logits
        network.train()
        return torch.nn.functional.cross_entropy(
            logits[0, :-1],
            ids[0, -keep + 1:],
        ).item()

    before = loss_of(model)
    output_dir = train_adapters(model, tokenizer, settings)
    after = loss_of(model)

    assert after < before
    assert [path.name for path in checkpoint_dirs(output_dir)] == [
        "step-000004",
        "step-000008",
    ]
    assert not (output_dir / "step-000004" / TRAINER_STATE_FILE).exists()
    assert (output_dir / "step-000008" / TRAINER_STATE_FILE).exists()


@needs_tokenizer
def test_rerun_resumes_from_the_last_checkpoint(tokenizer, tmp_path) -> None:
    from peft import load_peft_weights

    settings = _settings(tmp_path, max_steps=2)
    output_dir = train_adapters(_tiny_model(len(tokenizer)), tokenizer, settings)
    saved = load_peft_weights(str(checkpoint_dirs(output_dir)[-1]))

    # Nothing is left to train, so the model must hold the saved weights.
    resumed = _tiny_model(len(tokenizer))
    train_adapters(resumed, tokenizer, settings)
    wrapped = _adapter_weights(resumed)

    assert set(wrapped) == set(saved)
    assert all(torch.equal(wrapped[name], saved[name]) for name in saved)

    settings.finetune.max_steps = 4
    train_adapters(_tiny_model(len(tokenizer)), tokenizer, settings)

    assert [path.name for path in checkpoint_dirs(output_dir)] == [
        "step-000002",
        "step-000004",
    ]
    continued = load_peft_weights(str(checkpoint_dirs(output_dir)[-1]))
    assert any(not torch.equal(continued[name], saved[name]) for name in saved)


@needs_tokenizer
def test_changed_settings_cannot_resume_a_run(tokenizer, tmp_path) -> None:
    settings = _settings(tmp_path, max_steps=2)
    train_adapters(_tiny_model(len(tokenizer)), tokenizer, settings)

    settings.finetune.learning_rate = 5e-4

    with pytest.raises(ValueError, match="adapters_dir"):
        train_adapters(_tiny_model(len(tokenizer)), tokenizer, settings)


@needs_tokenizer
def test_merged_model_matches_the_adapter_and_differs_from_base(tokenizer, tmp_path) -> None:
    settings = _settings(tmp_path)
    trained = _tiny_model(len(tokenizer))
    output_dir = train_adapters(trained, tokenizer, settings)
    adapter = checkpoint_dirs(output_dir)[-1]

    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    trained.eval()

    with torch.no_grad():
        expected = trained(input_ids=ids).logits
        merged = merge_adapter(_tiny_model(len(tokenizer)), adapter).eval()
        actual = merged(input_ids=ids).logits
        base = _tiny_model(len(tokenizer)).eval()(input_ids=ids).logits

    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-3)
    assert not torch.allclose(actual, base, atol=1e-4, rtol=1e-3)


def test_stage_requires_a_selected_adapter(tmp_path) -> None:
    context = SimpleNamespace(
        model=_tiny_model(64),
        settings=_settings(tmp_path),
    )

    with pytest.raises(ValueError, match="adapter_path"):
        TransferLearningStage().apply(context)

    context.settings.finetune.adapter_path = "missing"

    with pytest.raises(FileNotFoundError, match="LoRA adapter"):
        TransferLearningStage().apply(context)


def test_stage_merges_the_selected_adapter(tmp_path) -> None:
    model, _ = _prepare_lora_model(_tiny_model(64))
    model.save_pretrained(tmp_path / "adapter", save_embedding_layers=False)

    context = SimpleNamespace(
        model=_tiny_model(64),
        settings=_settings(tmp_path, adapter_path="adapter"),
    )

    TransferLearningStage().apply(context)

    assert not any("lora_" in name for name, _ in context.model.named_parameters())


def test_enable_fused_state_moves_loaded_step_and_forces_fused() -> None:
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.1)
    optimizer.defaults["fused"] = True

    parameter.grad = torch.ones(2)
    optimizer.step()

    _enable_fused_state(optimizer)

    assert optimizer.param_groups[0]["fused"] is True
    assert optimizer.state[parameter]["step"].device == parameter.device
    assert optimizer.state[parameter]["step"].dtype == torch.float32
