# Efficient AI CS6013 - Qwen3.5-4B Compression (IITB Fall 2026)

This repository implements a model-compression recipe for **Qwen3.5-4B**, focusing on reducing model size while maintaining performance on math-domain tasks (evaluated via MMLU-Pro Math).

## 🚀 Quick Start

### 1. Compression
To compress a Hugging Face model checkpoint, use the `compress.py` entry point:

```bash
python compress.py \
  --model_name "Qwen/Qwen3.5-4B" \
  --checkpoint_path "/path/to/hf/model" \
  --output_path "/path/to/compressed/checkpoint"
```

### 2. Decompression
To restore a compressed checkpoint back into a Hugging Face-compatible format:

```bash
python decompress.py \
  --model_name "Qwen/Qwen3.5-4B" \
  --checkpoint_path "/path/to/compressed/checkpoint" \
  --output_path "/path/to/restored/hf/model"
```

### 3. Evaluation
The evaluation pipeline compresses the model, restores it, and then runs the 120 sample HMMT problems in `datasets/CS6013_sample_hmmt`. Prompt, sampling and scoring mirror the course evaluator.

```bash
uv run python -u -m evaluation.eval_submission \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens 32000 \
  --limit 120
```
- Use `--limit 1` for a smoke test.
- Results are stored in `evaluation/results/hmmt/hmmt.json`.

## 🛠 Architecture & Implementation

### Mirrored Structure
To balance development ergonomics with submission requirements, this repository uses a mirrored implementation logic:
- **Development**: New features and experiments are implemented in the root `compression/` and `decompression/` directories.
- **Submission**: Changes are mirrored to the `submission/` directory to ensure the submission-facing interface remains byte-for-byte compatible and isolated.

### Key Features Implemented
- **Algorithms**: GPTQ (8-bit, and mixed 2/4-bit for the 10% tier), quantization-aware training, and magnitude pruning.
- **Calibration**: Calibration on the model's own math transcripts or NuminaMath samples.
- **Recovery**: `TransferLearningStage` (LoRA) and `QATStage` to recover accuracy after quantization.
- **Storage**: `model.czip` with a math-vocabulary embedding, logit sharpening and code rounding.

## 📈 Progress Tracking

Detailed implementation progress, completed milestones, and pending tasks are tracked in [PROGRESS.md](PROGRESS.md).

## 📦 Dependencies
Managed via `uv`. Install dependencies using:
```bash
uv sync
```
