#!/bin/bash

LIMIT=120
MAX_NEW_TOKENS=32000
# Course eval environment (CS6013Fall_ProjectEval/environment.sh).
export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.80
export EVAL_MAX_NUM_SEQS=120
SUBMISSION_CODE=submission/code.py
CZIP_CODE=submission/code_zip.py
CZIP=False

mkdir -p logs

if [ "$CZIP" = True ]; then
  SELECTED_CODE="$CZIP_CODE"
else
  SELECTED_CODE="$SUBMISSION_CODE"
fi

uv run python -u -m evaluation.eval_submission \
  --submission "$SELECTED_CODE" \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --limit "$LIMIT" \
  > logs/eval_submission.log 2>&1

if [ $? -ne 0 ]; then
  exit 1
fi