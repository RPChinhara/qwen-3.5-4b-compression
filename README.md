# Efficient AI CS6013 2026 Fall (IITB)

This repository develops a CS6013: Efficient AI model-compression recipe for Qwen3.5-4B and tests on the math domain.
Omit `--sparsity` to use `submission/configs/default.yaml`, or provide it for
a one-off experiment override.

## Evaluate a submission

```bash
python evaluation/eval_submission.py \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B
```

This compresses the model with the submission, restores it to HF format, then
runs MMLU-Pro Math (default: 10 samples each). Use `--limit 1` for a
smoke test.
