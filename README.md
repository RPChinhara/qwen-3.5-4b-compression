# Efficient AI CS6013 2026 Fall (IITB)

This repository develops a CS6013: Efficient AI model-compression recipe for Qwen3.5-4B and tests on the math domain.

## Evaluate a submission

Runs using the configurations from `submission/configs/default.yaml`. Change to run various experiments.

```bash
uv run python -u -m evaluation.eval_submission \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens 32000 \
  --limit 100
```

This compresses the model with the submission, restores it to HF format, and then runs MMLU-Pro Math (default: 10 samples per run). Use `--limit 1` for a smoke test.

Results are stored in `evaluation/results/submission/mmlu_pro_math.json`.