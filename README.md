# efficient_ai_CS6013_2026Fall

This repository develops one CS6013 model-compression recipe incrementally.
The current method is magnitude pruning; its implementation and experiment
workflow are documented in [submission/README.md](submission/README.md).
Omit `--sparsity` to use `submission/configs/default.yaml`, or provide it for
a one-off experiment override.

## Evaluate a submission

```bash
python evaluation/eval_submission.py \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B
```

This compresses the model with the submission, restores it to HF format, then
runs GPQA Diamond and MMLU-Pro (default: 10 samples each). Use `--limit 1` for a
smoke test.
