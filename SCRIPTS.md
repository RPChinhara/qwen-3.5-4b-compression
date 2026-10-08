### Smoke test

```bash
uv run python -u -m evaluation.eval_submission \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens 32000 \
  --limit 10 \
  > logs/eval_submission_smoke_test.log 2>&1
```

```bash
uv run python -u -m evaluation.eval_submission \
  --submission submission/aqlm.py \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens 32000 \
  --limit 100 \
  > logs/eval_aqlm.log 2>&1
```

### Full evaluation

```bash
uv run python -u -m evaluation.eval_submission \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B \
  --max-new-tokens 32000 \
  --limit 100 \
  > logs/eval_submission.log 2>&1
```

### Check Checkpoint size

```bash
cd /home/rudrac/eval_script/check_compression
uv run python check_compression.py \
--student /home/rudrac/qwen-3.5-4b-compression/models/latest/compressed/compressed.pt/ \
--output-dir results
cd /home/rudrac/qwen-3.5-4b-compression
```

# Upload to HuggingFace

```bash
cd /home/rudrac/qwen-3.5-4b-compression/models/latest/compressed/compressed.pt
hf upload <model_name> .
cd /home/rudrac/qwen-3.5-4b-compression
```