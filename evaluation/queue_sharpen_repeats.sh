#!/bin/bash
# Repeat HMMT evals of the 20% and 40% models with and without x3 sharpening,
# since one run swings by about 9/120 even with a fixed seed. Together with the
# runs already saved, each model ends up with 4 runs.
#
# Run in screen: ./evaluation/queue_sharpen_repeats.sh <restored_dir_prefix>
# Expects <prefix>_20 and <prefix>_40 sharpened models from decompress.py.
# Results: logs/queue/summary.txt, evaluation/results/queue/repeats/

set -u
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.80
export EVAL_MAX_NUM_SEQS=120

PREFIX=$1
OUT=logs/queue/repeats
RESULTS=evaluation/results/queue/repeats
mkdir -p "$OUT" "$RESULTS"

note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

gpu_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1
}

# Another eval may start in the gap, so wait before each run.
wait_for_gpu() {
  while [ "$(gpu_used)" -gt 2000 ]; do
    sleep 30
  done
}

restore_baseline() {
  [ -e "${PREFIX}_base_$1" ] && return
  CUDA_VISIBLE_DEVICES= uv run python decompress.py \
    --checkpoint_path "$2/compressed/compressed.pt" \
    --output_path "${PREFIX}_base_$1" > "$OUT/restore_$1.log" 2>&1 \
    || note "Baseline $1 restore FAILED, see $OUT/restore_$1.log"
}

# model_dir name
run_once() {
  local target="$RESULTS/$2"

  wait_for_gpu

  if uv run python -u evaluation/run_eval.py --model "$1" --benchmarks hmmt \
    --limit 120 --output-dir "$target" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto > "$OUT/$2.log" 2>&1; then
    note "repeat $2: $(tail -n 20 "$OUT/$2.log" | grep -a -o 'accuracy=.*')"
  else
    note "repeat $2: eval FAILED, see $OUT/$2.log"
  fi
}

restore_baseline 20 models/latest_20pct_53of120
restore_baseline 40 models/latest_40pct_56of120
note "Repeats starting: 11 evals"

run_once "${PREFIX}_base_20" base20_run2
run_once "${PREFIX}_base_40" base40_run2
run_once "${PREFIX}_40" sharp40_run2

for run in 3 4; do
  run_once "${PREFIX}_base_20" "base20_run$run"
  run_once "${PREFIX}_20" "sharp20_run$run"
  run_once "${PREFIX}_base_40" "base40_run$run"
  run_once "${PREFIX}_40" "sharp40_run$run"
done

uv run python - <<'PY' | tee -a logs/queue/summary.txt
import json
from pathlib import Path
from statistics import mean, stdev

saved = {
    "base20": ["models/latest_20pct_53of120/evaluation/hmmt.json"],
    "sharp20": [
        "evaluation/results/queue/sharpen_20pct_x3/hmmt.json",
        "evaluation/results/queue/sharpen3_20pct/hmmt.json",
    ],
    "base40": ["models/latest_40pct_56of120/evaluation/hmmt.json"],
    "sharp40": ["evaluation/results/queue/sharpen3_40pct/hmmt.json"],
}

for name, paths in saved.items():
    paths = paths + sorted(str(p) for p in Path("evaluation/results/queue/repeats").glob(f"{name}_run*/hmmt.json"))
    summaries = [json.load(open(path))["summary"] for path in paths]
    correct = [s["num_correct"] for s in summaries]
    parsed = [s["num_parsed"] for s in summaries]
    spread = f"{stdev(correct):.1f}" if len(correct) > 1 else "n/a"
    print(f"{name}: scores {correct}, mean {mean(correct):.1f}, sd {spread}, mean parsed {mean(parsed):.1f}")
PY
note "Repeats finished"
