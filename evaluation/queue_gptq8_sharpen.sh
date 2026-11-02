#!/bin/bash
# After queue_gptq8.sh ends, evaluate the x3 sharpened 8-bit 40% candidate 4
# times, but only if the unsharpened 8-bit mean beats the unsharpened 4-bit mean.
#
# Run in screen: ./evaluation/queue_gptq8_sharpen.sh <restored_dir>
# Expects <restored_dir> restored from models/candidate_40pct_gptq8_sharpen3.
# Results: logs/queue/summary.txt, evaluation/results/queue/repeats/gptq8sharp_run*/

set -u
set -o pipefail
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

while pgrep -f "evaluation/queue_gptq8[.]sh" > /dev/null; do
  sleep 60
done

if ! uv run python - <<'PY' | tee -a logs/queue/summary.txt
import json
from pathlib import Path
from statistics import mean
import sys

def scores(name, saved=()):
    paths = list(saved) + sorted(Path("evaluation/results/queue/repeats").glob(f"{name}_run*/hmmt.json"))
    return [json.load(open(path))["summary"]["num_correct"] for path in paths]

gptq8 = scores("gptq8")
base40 = scores("base40", ["models/latest_40pct_56of120/evaluation/hmmt.json"])

if len(gptq8) != 4:
    print(f"gptq8 sharpen gate: expected 4 runs, found {gptq8}")
    sys.exit(1)

passed = mean(gptq8) > mean(base40)
print(f"gptq8 sharpen gate: gptq8 {mean(gptq8):.1f}, base40 {mean(base40):.1f}, {'passed' if passed else 'failed'}")
sys.exit(0 if passed else 1)
PY
then
  note "gptq8 sharpening not run"
  exit 0
fi

for run in 1 2 3 4; do
  while [ "$(gpu_used)" -gt 2000 ]; do
    sleep 30
  done

  if uv run python -u evaluation/run_eval.py --model "$RESTORED" --benchmarks hmmt \
    --limit 120 --output-dir "$RESULTS/gptq8sharp_run$run" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto > "$OUT/gptq8sharp_run$run.log" 2>&1; then
    note "repeat gptq8sharp_run$run: $(tail -n 20 "$OUT/gptq8sharp_run$run.log" | grep -a -o 'accuracy=.*')"
  else
    note "repeat gptq8sharp_run$run: eval FAILED, see $OUT/gptq8sharp_run$run.log"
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
    "gptq8sharp": [],
}

for name, paths in saved.items():
    paths = paths + sorted(str(p) for p in Path("evaluation/results/queue/repeats").glob(f"{name}_run*/hmmt.json"))
    summaries = [json.load(open(path))["summary"] for path in paths]
    correct = [s["num_correct"] for s in summaries]
    parsed = [s["num_parsed"] for s in summaries]
    spread = f"{stdev(correct):.1f}" if len(correct) > 1 else "n/a"
    print(f"{name}: scores {correct}, mean {mean(correct):.1f}, sd {spread}, mean parsed {mean(parsed):.1f}")
PY
note "gptq8 sharpened evals finished"
