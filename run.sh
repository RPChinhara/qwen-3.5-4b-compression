#!/bin/bash

LIMIT=120
MAX_NEW_TOKENS=32000
# Course eval environment (CS6013Fall_ProjectEval/environment.sh), except its 0.80 GPU utilization.
export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.45
export EVAL_MAX_NUM_SEQS=120
# QAT runs close to the GPU limit, so avoid losing memory to fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SUBMISSION_CODE=submission/code.py
CZIP_CODE=submission/code_zip.py
CZIP=False

mkdir -p logs

if [ "$CZIP" = True ]; then
  SELECTED_CODE="$CZIP_CODE"
else
  SELECTED_CODE="$SUBMISSION_CODE"
fi

WORK_DIR=$(mktemp -d /tmp/eval_submission_XXXXXXXX)
OUTPUT_DIR=evaluation/results/hmmt

echo "Running. Follow progress with: tail -f logs/eval_submission.log"

uv run python -u -m evaluation.eval_submission \
  --submission "$SELECTED_CODE" \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --limit "$LIMIT" \
  --work-dir "$WORK_DIR" \
  --output-dir "$OUTPUT_DIR" \
  > logs/eval_submission.log 2>&1

if [ $? -ne 0 ]; then
  echo "Failed. See logs/eval_submission.log"
  exit 1
fi

uv run python scripts_summary.py "$WORK_DIR/compressed.pt" "$OUTPUT_DIR/hmmt.json" \
  | tee logs/run_summary.txt