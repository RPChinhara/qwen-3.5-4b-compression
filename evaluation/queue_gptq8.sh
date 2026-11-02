#!/bin/bash
# Evaluate the 8-bit 40% candidate 4 times after queue_sharpen_repeats.sh ends,
# then compare its mean with the 4-bit 40% runs.
#
# Run in screen: ./evaluation/queue_gptq8.sh <restored_dir>
# Results: logs/queue/summary.txt, evaluation/results/queue/repeats/gptq8_run*/

set -u
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.80
export EVAL_MAX_NUM_SEQS=120

RESTORED=$1
OUT=logs/queue/repeats
RESULTS=evaluation/results/queue/repeats

note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

gpu_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1
}

while pgrep -f "evaluation/queue_sharpen_repeats[.]sh" > /dev/null; do
  sleep 60
done

for run in 1 2 3 4; do
  while [ "$(gpu_used)" -gt 2000 ]; do
    sleep 30
  done

  if uv run python -u evaluation/run_eval.py --model "$RESTORED" --benchmarks hmmt \
    --limit 120 --output-dir "$RESULTS/gptq8_run$run" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto > "$OUT/gptq8_run$run.log" 2>&1; then
    note "repeat gptq8_run$run: $(tail -n 20 "$OUT/gptq8_run$run.log" | grep -a -o 'accuracy=.*')"
  else
    note "repeat gptq8_run$run: eval FAILED, see $OUT/gptq8_run$run.log"
  fi
done

uv run python - <<'PY' | tee -a logs/queue/summary.txt
import json
from pathlib import Path
from statistics import mean, stdev

saved = {
    "base40": ["models/latest_40pct_56of120/evaluation/hmmt.json"],
    "sharp40": ["evaluation/results/queue/sharpen3_40pct/hmmt.json"],
    "gptq8": [],
}

for name, paths in saved.items():
    paths = paths + sorted(str(p) for p in Path("evaluation/results/queue/repeats").glob(f"{name}_run*/hmmt.json"))
    summaries = [json.load(open(path))["summary"] for path in paths]
    correct = [s["num_correct"] for s in summaries]
    parsed = [s["num_parsed"] for s in summaries]
    spread = f"{stdev(correct):.1f}" if len(correct) > 1 else "n/a"
    print(f"{name}: scores {correct}, mean {mean(correct):.1f}, sd {spread}, mean parsed {mean(parsed):.1f}")
PY
note "gptq8 evals finished"
