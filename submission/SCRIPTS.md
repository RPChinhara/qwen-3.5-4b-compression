```bash
OMP_NUM_THREADS=16 \
MKL_NUM_THREADS=16 \
OPENBLAS_NUM_THREADS=16 \
NUMEXPR_NUM_THREADS=16 \
VECLIB_MAXIMUM_THREADS=16 \
BLIS_NUM_THREADS=16 \
TORCH_NUM_THREADS=16 \
TOKENIZERS_PARALLELISM=false \
uv run python evaluation/run_eval.py \
    --model Qwen/Qwen3.5-4B \
    --limit 5 \
    --benchmark mmlu_pro \
    --categories math
    --batch-size 1 \
    --max-new-tokens 32000
```

### Smoke test

```bash
OMP_NUM_THREADS=16 \
MKL_NUM_THREADS=16 \
OPENBLAS_NUM_THREADS=16 \
NUMEXPR_NUM_THREADS=16 \
VECLIB_MAXIMUM_THREADS=16 \
BLIS_NUM_THREADS=16 \
TORCH_NUM_THREADS=16 \
TOKENIZERS_PARALLELISM=false \
uv run python evaluation/eval_submission.py \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens 32000 \
  --limit 1 \
  --output-dir results \
```