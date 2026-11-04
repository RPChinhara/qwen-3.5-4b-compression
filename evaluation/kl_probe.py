#!/usr/bin/env python3
"""KL of a restored model against the LoRA-merged teacher on held-out transcripts.

The fixed measure for the 10% ablation: the same held-out transcripts
(``probe.jsonl``: base-model attempts at problems outside train.jsonl),
positions and teacher for every model, so results compare across runs. ``--weights`` swaps
dense tensors into the teacher instead, to score a quantizer before QAT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from safetensors import safe_open
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from submission.compression.gptq import repair_triton_autotuners
from submission.compression.utils import load_settings
from submission.recovery.transfer_learning import merge_adapter


PROBE_FILE = Path("datasets/math_transcripts/probe.jsonl")
MAX_TOKENS = 6000
# Every eighth position, to keep the teacher's logits small.
STRIDE = 8


def load_probe(tokenizer, samples: int) -> list[torch.Tensor]:
    rows = [json.loads(line) for line in PROBE_FILE.read_text(encoding="utf-8").splitlines()]
    rows = rows[:samples]
    return [
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": row["problem"]},
                {"role": "assistant", "content": row["response"]},
            ],
            return_tensors="pt",
            return_dict=True,
        )["input_ids"][:, :MAX_TOKENS]
        for row in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Restored Hugging Face directory")
    source.add_argument("--weights", type=Path, help="Dense tensors to load into the teacher")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--output", type=Path, help="Append the result here as JSON")
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    settings = load_settings()
    base = settings.model.base_model
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)

    def load(path: str) -> torch.nn.Module:
        return AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        ).eval()

    teacher = merge_adapter(load(base), Path(settings.finetune.adapter_path))

    if args.model:
        student = load(str(args.model))
    else:
        student = merge_adapter(load(base), Path(settings.finetune.adapter_path))
        parameters = dict(student.named_parameters())
        loaded = 0
        with safe_open(args.weights, framework="pt") as file, torch.no_grad():
            for name in file.keys():
                # QAT init files also carry scales and bits.
                if name in parameters:
                    parameters[name].copy_(file.get_tensor(name))
                    loaded += 1
        if not loaded:
            raise ValueError(f"No model parameters in {args.weights}")
        print(f"[kl_probe] loaded {loaded} tensors from {args.weights}")

    repair_triton_autotuners()

    per_sample = []
    with torch.no_grad():
        for input_ids in load_probe(tokenizer, args.samples):
            input_ids = input_ids.cuda()
            positions = torch.arange(0, input_ids.shape[1] - 1, STRIDE, device="cuda")
            reference = teacher(input_ids=input_ids, logits_to_keep=positions).logits[0].float()
            logits = student(input_ids=input_ids, logits_to_keep=positions).logits[0].float()
            per_sample.append(
                F.kl_div(
                    F.log_softmax(logits, -1),
                    F.log_softmax(reference, -1),
                    log_target=True,
                    reduction="none",
                ).sum(-1).mean().item()
            )
            del reference, logits

    result = {
        "label": args.label or str(args.model or args.weights),
        "kl": sum(per_sample) / len(per_sample),
        "per_sample": [round(value, 4) for value in per_sample],
    }
    print(f"[kl_probe] {json.dumps(result)}")

    if args.output:
        with args.output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
