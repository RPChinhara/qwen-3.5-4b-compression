# Evaluation scripts (HMMT + GPQA Diamond + MMLU-Pro)

Zero-shot generative evaluation of Hugging Face instruction models using vLLM
for inference.

## HMMT (default)

`evaluate_hmmt.py` runs the 120 problems in `datasets/CS6013_sample_hmmt` and
mirrors the course evaluator: its math prompt, its sampling (`temperature=1.0`,
`top_p=0.95`, `top_k=20`, `presence_penalty=1.5`, `seed=42`, thinking on) and
its scoring (last `\boxed{}`, then normalization and `math_verify`). The course
serves vLLM 0.22.0 through its API server; this repo runs vLLM in-process.

```bash
python evaluation/run_eval.py --model <checkpoint> --output-dir evaluation/results/hmmt
```

`--benchmarks math_dev` runs the held-out problems from
`generate_transcripts.py` the same way. `select_adapter.py` uses it to compare
LoRA checkpoints with the base model.

## GPQA Diamond and MMLU-Pro

These use a prompt that asks for a boxed choice letter, e.g. `\boxed{A}`.

## Base model

`Qwen/Qwen3-4B-Instruct-2507`

## Datasets

| Benchmark | Dataset | Subset / split |
| --- | --- | --- |
| GPQA Diamond | `Idavidrein/gpqa` | `gpqa_diamond` / `train` (198 Qs) |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` | `test` (default) |

### GPQA Diamond category distribution

**High-level domain** (198 total)

| Category | Count |
| --- | ---: |
| Chemistry | 93 |
| Physics | 86 |
| Biology | 19 |

**Subdomain**

| Subdomain | Count |
| --- | ---: |
| Organic Chemistry | 72 |
| Quantum Mechanics | 25 |
| Chemistry (general) | 20 |
| Physics (general) | 19 |
| Molecular Biology | 15 |
| High-energy particle physics | 14 |
| Astrophysics | 13 |
| Relativistic Mechanics | 7 |
| Electromagnetism and Photonics | 6 |
| Genetics | 4 |
| Inorganic Chemistry | 1 |
| Optics and Acoustics | 1 |
| Condensed Matter Physics | 1 |

### MMLU-Pro category distribution

**Test split** (12,032 total; default eval split)

| Category | Count |
| --- | ---: |
| math | 1351 |
| physics | 1299 |
| chemistry | 1132 |
| law | 1101 |
| engineering | 969 |
| other | 924 |
| economics | 844 |
| health | 818 |
| psychology | 798 |
| business | 789 |
| biology | 717 |
| philosophy | 499 |
| computer science | 410 |
| history | 381 |

**Validation split** (70 total): 5 examples per category across the same 14 categories.

## Prompt format

Each question is sent through the model's chat template as:

```text
Answer the following multiple-choice question. Reason carefully, but keep
the reasoning concise. After reasoning, output the final answer on its own
last line using exactly this format: \boxed{X} where X is one of (A, B, C, D).
Do not write anything after that line. Example last line: \boxed{A}.

Question:
...

Choices:
A. ...
B. ...
...
```

Answers are extracted preferentially from `\boxed{X}`, with light fallbacks if
the model does not follow the format.

## vLLM backend

Evaluation initializes one in-process vLLM engine for the selected model or
restored checkpoint. The scripts set these defaults before importing vLLM, while
still allowing externally supplied values to override them:

```text
MAX_CONCURRENCY=50
EVAL_GPU_MEMORY_UTILIZATION=0.50
EVAL_MAX_NUM_SEQS=50
VLLM_USE_FLASHINFER_SAMPLER=0
```

`--batch-size` is retained for CLI compatibility. With vLLM, all pending
prompts are submitted to one asynchronous engine through a bounded queue.
`MAX_CONCURRENCY` limits application-level in-flight requests, while vLLM's
scheduler performs continuous batching according to `EVAL_MAX_NUM_SEQS`.
Completed requests refill available application slots immediately; the
evaluator still restores the original prompt order before scoring.

## Usage

From the project root (with the project venv activated):

```bash
# Quick smoke test (2 examples each)
python evaluation/run_eval.py --limit 2 --batch-size 1

# Full GPQA Diamond
python evaluation/evaluate_gpqa.py

# Full MMLU-Pro (slow; ~12k questions)
python evaluation/evaluate_mmlu_pro.py

# MMLU-Pro subset / category filter
python evaluation/evaluate_mmlu_pro.py --limit 100 --categories math physics

# Custom model
python evaluation/run_eval.py --model Qwen/Qwen3-4B-Instruct-2507 --benchmarks gpqa

# Enable datasets/HF library logging (off by default)
python evaluation/evaluate_gpqa.py --verbose

# Evaluate a compression submission (compress -> restore -> 10-sample eval)
python evaluation/eval_submission.py \
  --submission submission/code.py \
  --model Qwen/Qwen3-4B-Instruct-2507
```

Library logging (transformers, datasets, Hugging Face Hub warnings) is **off by
default**. Pass `--verbose` to turn it on. Eval progress bars (`tqdm`) stay enabled.

Results are written under `evaluation/results/` as JSON with overall accuracy,
parse rate, and per-example predictions.

Default generation length is `--max-new-tokens 4096` so the model has room to
finish reasoning and emit `\boxed{X}`.
