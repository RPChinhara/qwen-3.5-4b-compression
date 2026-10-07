"""
AQLM quantization + BF16 dequantization adapter for CS6013.

Public API intentionally matches the GPTQ adapter:

    quantize_model(model_path, output_directory, settings)
    dequantize_to_bf16(model_name, checkpoint_path, output_path)

AQLM quantization is performed using the official AQLM repository.

IMPORTANT:
    AQLM's model utilities do not natively understand the full Qwen3.5
    multimodal wrapper. We therefore quantize the Qwen3.5 language model
    while preserving the original multimodal architecture.

The final dequantized checkpoint is restored as:

    Qwen3_5ForConditionalGeneration

with:

    model.language_model.*
    model.visual.*

"""

from __future__ import annotations

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)


# ============================================================================
# Configuration
# ============================================================================

DEFAULT_NUM_CODEBOOKS = 1
DEFAULT_NBITS_PER_CODEBOOK = 2

DEFAULT_OUT_GROUP_SIZE = 1
DEFAULT_IN_GROUP_SIZE = 8

DEFAULT_CODEBOOK_VALUE_NBITS = 16
DEFAULT_CODEBOOK_VALUE_NUM_GROUPS = 1
DEFAULT_SCALE_NBITS = 0

# ------------------------------------------------------------
# SMOKE TEST defaults.
#
# Once this works, increase these:
#
#   nsamples       -> 128 / 256 / 512 / 1024
#   seqlen         -> 1024 / 2048
#   max_epochs     -> 5
# ------------------------------------------------------------

DEFAULT_NSAMPLES = 8
DEFAULT_VAL_SIZE = 2
DEFAULT_MODEL_SEQLEN = 512

DEFAULT_MAX_EPOCHS = 1
DEFAULT_STEPS_PER_EPOCH = 10

DEFAULT_FINETUNE_MAX_EPOCHS = 0
DEFAULT_FINETUNE_BATCH_SIZE = 1


# ============================================================================
# AQLM repository
# ============================================================================

def _load_aqlm_main(repo: str | Path | None = None):
    """
    Import the official AQLM repository's main.py.

    Expected layout:

        third_party/
            AQLM/
                main.py
                aq_engine.py
                src/
                    aq.py
                    datautils.py
                    modelutils.py
                    ...
    """

    if repo is None:
        repo = Path(__file__).resolve().parent.parent / "third_party" / "AQLM"
    else:
        repo = Path(repo).expanduser().resolve()

    if not (repo / "main.py").is_file():
        raise FileNotFoundError(
            f"AQLM repository not found.\n"
            f"Expected: {repo / 'main.py'}\n\n"
            f"Either clone AQLM into third_party/AQLM or pass "
            f"--aqlm-repo."
        )

    repo_str = str(repo)

    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    main_path = repo / "main.py"

    spec = importlib.util.spec_from_file_location(
        "aqlm_repo_main_cs6013",
        main_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not import AQLM main.py from {main_path}"
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    return module


# ============================================================================
# Qwen3.5 architecture helpers
# ============================================================================

def _is_qwen35_config(config) -> bool:
    """
    True for the full Qwen3.5 multimodal configuration.
    """

    return (
        getattr(config, "model_type", None) == "qwen3_5"
        and hasattr(config, "text_config")
        and hasattr(config, "vision_config")
    )


def _get_qwen35_language_model(model):
    """
    Return the text/language component of the full Qwen3.5 model.

    Expected:

        Qwen3_5ForConditionalGeneration
            └── model
                 ├── visual
                 └── language_model

    """

    if not hasattr(model, "model"):
        raise AttributeError(
            "Expected Qwen3.5 model to have `.model`."
        )

    multimodal = model.model

    if not hasattr(multimodal, "language_model"):
        raise AttributeError(
            "Qwen3.5 multimodal model does not expose "
            "`.model.language_model`."
        )

    return multimodal.language_model


def _get_qwen35_layers(model):
    """
    Return the 32 language-model transformer blocks.
    """

    language_model = _get_qwen35_language_model(model)

    if not hasattr(language_model, "layers"):
        raise AttributeError(
            "Qwen3.5 language model does not expose `.layers`."
        )

    return language_model.layers


# ============================================================================
# AQLM arguments
# ============================================================================

def _default_aqlm_args(
    *,
    model_path: str,
    output_directory: str,
    dataset: str,
    devices: list[str] | None = None,
    nsamples: int = DEFAULT_NSAMPLES,
    val_size: int = DEFAULT_VAL_SIZE,
    model_seqlen: int = DEFAULT_MODEL_SEQLEN,
) -> Namespace:

    if devices is None:
        if torch.cuda.is_available():
            devices = [
                f"cuda:{i}"
                for i in range(torch.cuda.device_count())
            ]
        else:
            devices = ["cpu"]

    torch_devices = [
        torch.device(device)
        for device in devices
    ]

    return Namespace(

        # ------------------------------------------------------------
        # Model/data
        # ------------------------------------------------------------

        model_path=model_path,
        dataset=dataset,

        nsamples=nsamples,
        val_size=val_size,

        seed=0,

        model_seqlen=model_seqlen,

        use_fast_tokenizer=False,
        trust_remote_code=True,

        # ------------------------------------------------------------
        # Devices
        # ------------------------------------------------------------

        devices=torch_devices,

        dtype="auto",

        # Important for your 10 GB GPU.
        offload_activations=True,

        # ------------------------------------------------------------
        # AQLM representation
        # ------------------------------------------------------------

        num_codebooks=DEFAULT_NUM_CODEBOOKS,

        nbits_per_codebook=DEFAULT_NBITS_PER_CODEBOOK,

        out_group_size=DEFAULT_OUT_GROUP_SIZE,

        in_group_size=DEFAULT_IN_GROUP_SIZE,

        codebook_value_nbits=DEFAULT_CODEBOOK_VALUE_NBITS,

        codebook_value_num_groups=DEFAULT_CODEBOOK_VALUE_NUM_GROUPS,

        scale_nbits=DEFAULT_SCALE_NBITS,

        # ------------------------------------------------------------
        # AQ optimization
        # ------------------------------------------------------------

        init_max_iter=100,

        init_max_points_per_centroid=None,

        use_faiss=False,

        lr=1e-4,

        beam_size=1,

        max_epochs=DEFAULT_MAX_EPOCHS,

        relative_mse_tolerance=0.01,

        steps_per_epoch=DEFAULT_STEPS_PER_EPOCH,

        print_frequency=10,

        # ------------------------------------------------------------
        # PV/groupwise finetuning
        #
        # Disabled for smoke test.
        # ------------------------------------------------------------

        finetune=False,

        finetune_max_epochs=DEFAULT_FINETUNE_MAX_EPOCHS,

        finetune_batch_size=DEFAULT_FINETUNE_BATCH_SIZE,

        finetune_early_stop=3,

        finetune_lr=1e-5,

        finetune_keep_best=True,

        local_batch_size=1,

        # ------------------------------------------------------------
        # Checkpoint
        # ------------------------------------------------------------

        save=output_directory,

        resume=None,

        load=None,

        no_quant=False,

        # ------------------------------------------------------------
        # Transformers
        # ------------------------------------------------------------

        attn_implementation="eager",

        # ------------------------------------------------------------
        # Logging/evaluation
        # ------------------------------------------------------------

        wandb=False,

        new_eval=False,

        dataset_name=None,
    )


# ============================================================================
# Quantization
# ============================================================================

def convert_from_hf_checkpoint(
    model_path: str | Path,
    output_directory: str | Path,
    settings: Any | None = None,
    sparsity: float | None = 0.0,
    *,
    aqlm_repo: str | Path | None = None,
    dataset: str = "wikitext2",
    nsamples: int = DEFAULT_NSAMPLES,
    val_size: int = DEFAULT_VAL_SIZE,
    model_seqlen: int = DEFAULT_MODEL_SEQLEN,
    devices: list[str] | None = None,
) -> None:

    del settings
    del sparsity

    model_path = str(model_path)

    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # Import official AQLM
    # ------------------------------------------------------------

    aqlm_main = _load_aqlm_main(aqlm_repo)

    args = _default_aqlm_args(
        model_path=model_path,
        output_directory=str(output_directory),
        dataset=dataset,
        devices=devices,
        nsamples=nsamples,
        val_size=val_size,
        model_seqlen=model_seqlen,
    )

    print()
    print("=" * 80)
    print("AQLM QWEN3.5 QUANTIZATION")
    print("=" * 80)

    print(f"model        : {model_path}")
    print(f"output       : {output_directory}")
    print(f"dataset      : {dataset}")
    print(f"nsamples     : {nsamples}")
    print(f"val_size     : {val_size}")
    print(f"seqlen       : {model_seqlen}")
    print(f"codebooks    : {args.num_codebooks}")
    print(f"bits/codebook: {args.nbits_per_codebook}")
    print(
        f"group        : "
        f"{args.out_group_size} x {args.in_group_size}"
    )
    print(f"devices      : {args.devices}")

    print("=" * 80)
    print()

    # ------------------------------------------------------------
    # Load FULL multimodal Qwen3.5 model.
    #
    # Do NOT use AQLM get_model() here because its architecture
    # helpers do not know about Qwen3.5 multimodal.
    # ------------------------------------------------------------

    config = AutoConfig.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    if not _is_qwen35_config(config):
        raise ValueError(
            "This AQLM adapter currently expects the full "
            "Qwen3.5 multimodal checkpoint.\n"
            f"Got model_type={getattr(config, 'model_type', None)!r}"
        )

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    model.eval()

    # ------------------------------------------------------------
    # Extract language model.
    # ------------------------------------------------------------

    language_model = _get_qwen35_language_model(model)

    layers = _get_qwen35_layers(model)

    print(
        f"Qwen3.5 language model layers: {len(layers)}"
    )

    print(
        f"Vision tower preserved: "
        f"{hasattr(model.model, 'visual')}"
    )

    # ------------------------------------------------------------
    # IMPORTANT
    #
    # AQLM's quantize_model() expects a standard language-model
    # object. For the actual Qwen3.5 language model we cannot simply
    # hand it the multimodal wrapper.
    #
    # We therefore temporarily construct a text-only Qwen3.5 model
    # whose weights are the language-model weights.
    #
    # This is ONLY the quantization working model.
    #
    # The final checkpoint remains multimodal.
    # ------------------------------------------------------------

    try:

        # Import AQLM helpers.
        #
        # We deliberately use AQLM's quantize_aq() directly instead
        # of its get_model() loader.
        quantize_aq = aqlm_main.quantize_aq

        # --------------------------------------------------------
        # AQLM expects get_layers(model) to find `.layers`.
        #
        # Create a very small adapter exposing the Qwen3.5
        # language model in the structure AQLM expects.
        # --------------------------------------------------------

        class _Qwen35AQLMWrapper(nn.Module):

            def __init__(self, language_model):
                super().__init__()

                self.model = language_model

                # AQLM modelutils commonly expects:
                #
                # model.model.layers
                #
                # so expose language model here.

                self.config = language_model.config

            @property
            def layers(self):
                return self.model.layers

            def get_input_embeddings(self):
                return self.model.embed_tokens

            def forward(
                self,
                input_ids=None,
                attention_mask=None,
                **kwargs,
            ):
                return self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **kwargs,
                )

        aqlm_model = _Qwen35AQLMWrapper(language_model)

        # --------------------------------------------------------
        # Patch AQLM's get_layers for this wrapper.
        #
        # This avoids modifying the AQLM repository itself.
        # --------------------------------------------------------

        original_get_layers = aqlm_main.get_layers

        def _patched_get_layers(m):
            if isinstance(m, _Qwen35AQLMWrapper):
                return m.model.layers

            return original_get_layers(m)

        aqlm_main.get_layers = _patched_get_layers

        # --------------------------------------------------------
        # Run official AQLM quantization.
        # --------------------------------------------------------

        print()
        print("Starting official AQLM quantization...")
        print()

        aqlm_main.quantize_model(
            aqlm_model,
            args,
        )

        # --------------------------------------------------------
        # Restore helper.
        # --------------------------------------------------------

        aqlm_main.get_layers = original_get_layers

    finally:

        del language_model

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------
    # Verify checkpoint.
    # ------------------------------------------------------------

    required = [
        "args.pt",
        "not_quantized_weights.pt",
    ]

    missing = [
        name
        for name in required
        if not (output_directory / name).is_file()
    ]

    if missing:
        raise RuntimeError(
            "AQLM did not produce the expected checkpoint files:\n"
            f"{missing}\n"
            f"Output directory: {output_directory}"
        )

    # At least one layer checkpoint must exist.
    layer_files = sorted(
        output_directory.glob("*.pth")
    )

    if not layer_files:
        raise RuntimeError(
            "AQLM produced no *.pth layer checkpoints."
        )

    print()
    print("=" * 80)
    print("AQLM QUANTIZATION COMPLETE")
    print("=" * 80)

    print(f"checkpoint: {output_directory}")
    print(f"layer files: {len(layer_files)}")

    print("=" * 80)


# ============================================================================
# AQLM module detection
# ============================================================================

def _is_aqlm_quantized_linear(
    module: nn.Module,
) -> bool:

    return (
        module.__class__.__name__ == "QuantizedLinear"
        and hasattr(module, "quantized_weight")
        and callable(module.quantized_weight)
    )


# ============================================================================
# Dense reconstruction
# ============================================================================

@torch.no_grad()
def _materialize_aqlm_layer(
    source_layer: nn.Module,
    target_layer: nn.Module,
) -> int:

    source_named = dict(
        source_layer.named_modules()
    )

    target_named = dict(
        target_layer.named_modules()
    )

    quantized_count = 0

    # ------------------------------------------------------------
    # Reconstruct every AQLM QuantizedLinear.
    # ------------------------------------------------------------

    for name, source_module in source_named.items():

        if not _is_aqlm_quantized_linear(
            source_module
        ):
            continue

        if name not in target_named:
            raise KeyError(
                f"AQLM module {name!r} does not exist "
                f"in target Qwen3.5 layer."
            )

        target_module = target_named[name]

        if not isinstance(
            target_module,
            nn.Linear,
        ):
            raise TypeError(
                f"Expected target {name!r} to be nn.Linear, "
                f"got {type(target_module)}"
            )

        # --------------------------------------------------------
        # THIS is the AQLM dequantization operation.
        #
        # It uses AQLM's own:
        #
        # codes
        #   ↓
        # codebooks
        #   ↓
        # scales
        #   ↓
        # dense weight
        # --------------------------------------------------------

        dense_weight = (
            source_module
            .quantized_weight()
            .detach()
            .to(
                device="cpu",
                dtype=torch.bfloat16,
            )
        )

        if (
            dense_weight.shape
            != target_module.weight.shape
        ):
            raise ValueError(
                f"Shape mismatch for {name}:\n"
                f"  AQLM:   {tuple(dense_weight.shape)}\n"
                f"  target: {tuple(target_module.weight.shape)}"
            )

        target_module.weight.data.copy_(
            dense_weight
        )

        # --------------------------------------------------------
        # Bias
        # --------------------------------------------------------

        if source_module.bias is not None:

            if target_module.bias is None:

                target_module.bias = nn.Parameter(
                    torch.empty(
                        source_module.bias.numel(),
                        dtype=torch.bfloat16,
                    )
                )

            target_module.bias.data.copy_(
                source_module.bias
                .detach()
                .to(
                    device="cpu",
                    dtype=torch.bfloat16,
                )
            )

        quantized_count += 1

    # ------------------------------------------------------------
    # Copy ordinary parameters from source layer.
    #
    # AQLM internal tensors belonging to QuantizedLinear are NOT
    # copied because their dense weights were reconstructed above.
    # ------------------------------------------------------------

    quantized_prefixes = []

    for name, module in source_named.items():

        if _is_aqlm_quantized_linear(module):

            quantized_prefixes.append(
                f"{name}.quantized_weight"
            )

            quantized_prefixes.append(
                f"{name}.bias"
            )

    source_state = source_layer.state_dict()

    target_state = target_layer.state_dict()

    ordinary_state = {}

    for name, value in source_state.items():

        # Skip AQLM internals.
        if any(
            name.startswith(prefix)
            for prefix in quantized_prefixes
        ):
            continue

        if name not in target_state:
            continue

        if (
            target_state[name].shape
            != value.shape
        ):
            continue

        ordinary_state[name] = (
            value.detach()
            .to(
                device="cpu",
                dtype=target_state[name].dtype,
            )
        )

    if ordinary_state:
        target_layer.load_state_dict(
            ordinary_state,
            strict=False,
        )

    return quantized_count


# ============================================================================
# Qwen3.5 full multimodal dequantization
# ============================================================================

@torch.no_grad()
def convert_to_hf_checkpoint(
    model_name: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    trust_remote_code: bool = True,
) -> None:

    checkpoint_path = Path(
        checkpoint_path
    ).expanduser().resolve()

    output_path = Path(
        output_path
    ).expanduser().resolve()

    if not checkpoint_path.is_dir():
        raise ValueError(
            f"AQLM checkpoint is not a directory:\n"
            f"{checkpoint_path}"
        )

    args_path = (
        checkpoint_path / "args.pt"
    )

    not_quantized_path = (
        checkpoint_path /
        "not_quantized_weights.pt"
    )

    if not args_path.is_file():
        raise FileNotFoundError(
            args_path
        )

    if not not_quantized_path.is_file():
        raise FileNotFoundError(
            not_quantized_path
        )

    # ------------------------------------------------------------
    # Load ORIGINAL multimodal config.
    # ------------------------------------------------------------

    config = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )

    if not _is_qwen35_config(config):
        raise ValueError(
            "Expected the full Qwen3.5 multimodal model."
        )

    text_config = config.text_config

    num_layers = text_config.num_hidden_layers

    print()
    print("=" * 80)
    print("AQLM -> FULL QWEN3.5 BF16")
    print("=" * 80)

    print(f"model      : {model_name}")
    print(f"checkpoint : {checkpoint_path}")
    print(f"output     : {output_path}")
    print(f"layers     : {num_layers}")

    print(
        "language layers: model.language_model.layers"
    )

    print(
        "vision tower: PRESERVED"
    )

    print("=" * 80)
    print()

    # ------------------------------------------------------------
    # Load FULL multimodal architecture.
    #
    # This is the critical difference from your old version.
    # ------------------------------------------------------------

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
        attn_implementation="eager",
    )

    model = model.to("cpu")

    # ------------------------------------------------------------
    # Get language model.
    # ------------------------------------------------------------

    language_model = _get_qwen35_language_model(
        model
    )

    target_layers = _get_qwen35_layers(
        model
    )

    if len(target_layers) != num_layers:
        raise RuntimeError(
            f"Expected {num_layers} layers but model "
            f"contains {len(target_layers)}."
        )

    # ------------------------------------------------------------
    # Dequantize layer by layer.
    # ------------------------------------------------------------

    total_quantized = 0

    for layer_idx in range(num_layers):

        layer_path = (
            checkpoint_path /
            f"{layer_idx}.pth"
        )

        if not layer_path.is_file():
            raise FileNotFoundError(
                f"Missing AQLM layer:\n"
                f"{layer_path}"
            )

        print(
            f"[{layer_idx + 1:02d}/{num_layers:02d}] "
            f"{layer_path.name}",
            flush=True,
        )

        source_layer = torch.load(
            layer_path,
            map_location="cpu",
            weights_only=False,
        )

        target_layer = target_layers[
            layer_idx
        ]

        total_quantized += (
            _materialize_aqlm_layer(
                source_layer,
                target_layer,
            )
        )

        del source_layer

    # ------------------------------------------------------------
    # Restore all non-quantized weights.
    #
    # This includes things AQLM deliberately didn't quantize.
    # ------------------------------------------------------------

    print()
    print(
        "Restoring non-quantized weights..."
    )

    not_quantized = torch.load(
        not_quantized_path,
        map_location="cpu",
        weights_only=False,
    )

    state = model.state_dict()

    restored_non_quantized = 0

    for name, value in not_quantized.items():

        if name not in state:

            raise KeyError(
                f"Non-quantized AQLM tensor is not present "
                f"in full Qwen3.5 model:\n"
                f"{name}"
            )

        if state[name].shape != value.shape:

            raise ValueError(
                f"Shape mismatch for {name}:\n"
                f"  checkpoint: {tuple(value.shape)}\n"
                f"  model:      {tuple(state[name].shape)}"
            )

        state[name].copy_(
            value.to(
                device="cpu",
                dtype=state[name].dtype,
            )
        )

        restored_non_quantized += 1

    model.load_state_dict(
        state,
        strict=False,
    )

    # ------------------------------------------------------------
    # Remove quantization metadata.
    # ------------------------------------------------------------

    if hasattr(
        model.config,
        "quantization_config",
    ):
        try:
            model.config.quantization_config = None
        except Exception:
            pass

    # ------------------------------------------------------------
    # Verify NO AQLM modules remain.
    # ------------------------------------------------------------

    remaining_quantized = [
        name
        for name, module
        in model.named_modules()
        if _is_aqlm_quantized_linear(module)
    ]

    if remaining_quantized:

        raise RuntimeError(
            "AQLM modules remain after dequantization:\n"
            f"{remaining_quantized[:20]}"
        )

    # ------------------------------------------------------------
    # Verify multimodal architecture.
    # ------------------------------------------------------------

    if not hasattr(
        model,
        "model",
    ):
        raise RuntimeError(
            "Restored model has no `.model`."
        )

    if not hasattr(
        model.model,
        "visual",
    ):
        raise RuntimeError(
            "Restored model lost its vision tower."
        )

    if not hasattr(
        model.model,
        "language_model",
    ):
        raise RuntimeError(
            "Restored model lost its language model."
        )

    # ------------------------------------------------------------
    # Save.
    # ------------------------------------------------------------

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(
        "Saving full multimodal BF16 checkpoint..."
    )

    model.save_pretrained(
        output_path,
        safe_serialization=True,
    )

    # ------------------------------------------------------------
    # Processor/tokenizer.
    # ------------------------------------------------------------

    try:

        processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )

        processor.save_pretrained(
            output_path
        )

        print(
            "Processor saved."
        )

    except Exception as exc:

        print(
            f"WARNING: could not save processor: {exc}"
        )

        # Still try tokenizer separately.
        try:

            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=trust_remote_code,
            )

            tokenizer.save_pretrained(
                output_path
            )

        except Exception as tokenizer_exc:

            print(
                "WARNING: could not save tokenizer: "
                f"{tokenizer_exc}"
            )

    # ------------------------------------------------------------
    # Final report.
    # ------------------------------------------------------------

    print()
    print("=" * 80)
    print("AQLM DEQUANTIZATION COMPLETE")
    print("=" * 80)

    print(
        f"quantized Linear layers reconstructed: "
        f"{total_quantized}"
    )

    print(
        f"non-quantized tensors restored: "
        f"{restored_non_quantized}"
    )

    print(
        f"vision tower preserved: "
        f"{hasattr(model.model, 'visual')}"
    )

    print(
        f"language model preserved: "
        f"{hasattr(model.model, 'language_model')}"
    )

    print(
        f"output: {output_path}"
    )

    print("=" * 80)

    del language_model
    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# CLI
# ============================================================================

def main():

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Qwen3.5 AQLM quantization/dequantization "
            "adapter for CS6013."
        )
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # ----------------------------------------------------------------
    # Quantize
    # ----------------------------------------------------------------

    q = subparsers.add_parser(
        "quantize"
    )

    q.add_argument(
        "model"
    )

    q.add_argument(
        "output"
    )

    q.add_argument(
        "--aqlm-repo",
        default=None,
    )

    q.add_argument(
        "--dataset",
        default="wikitext2",
    )

    q.add_argument(
        "--nsamples",
        type=int,
        default=DEFAULT_NSAMPLES,
    )

    q.add_argument(
        "--val-size",
        type=int,
        default=DEFAULT_VAL_SIZE,
    )

    q.add_argument(
        "--seqlen",
        type=int,
        default=DEFAULT_MODEL_SEQLEN,
    )

    q.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="Example: cuda:0",
    )

    # ----------------------------------------------------------------
    # Dequantize
    # ----------------------------------------------------------------

    d = subparsers.add_parser(
        "dequantize"
    )

    d.add_argument(
        "model"
    )

    d.add_argument(
        "checkpoint"
    )

    d.add_argument(
        "output"
    )

    d.add_argument(
        "--aqlm-repo",
        default=None,
    )

    args = parser.parse_args()

    if args.command == "quantize":

        convert_from_hf_checkpoint(
            model_path=args.model,
            output_directory=args.output,
            aqlm_repo=args.aqlm_repo,
            dataset=args.dataset,
            nsamples=args.nsamples,
            val_size=args.val_size,
            model_seqlen=args.seqlen,
            devices=args.devices,
        )

    elif args.command == "dequantize":

        convert_to_hf_checkpoint(
            model_name=args.model,
            checkpoint_path=args.checkpoint,
            output_path=args.output,
        )


if __name__ == "__main__":
    main()