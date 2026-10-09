LIMIT=100
MAX_NEW_TOKENS=32000
SUBMISSION_CODE=submission/code.py

mkdir -p logs

uv run python -u -m evaluation.eval_submission \
  --submission "$SUBMISSION_CODE" \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --limit "$LIMIT" \
  > logs/eval_submission.log 2>&1