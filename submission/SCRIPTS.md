```bash
OMP_NUM_THREADS=4 \
MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 \
NUMEXPR_NUM_THREADS=4 \
VECLIB_MAXIMUM_THREADS=4 \
BLIS_NUM_THREADS=4 \
TORCH_NUM_THREADS=4 \
TOKENIZERS_PARALLELISM=false \
uv run python evaluation/run_eval.py \
    --model Qwen/Qwen3.5-4B \
    --limit 2 \
    --batch-size 1 \
    --max-new-tokens 512
```