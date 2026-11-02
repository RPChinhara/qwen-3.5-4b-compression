#!/bin/bash
# Evaluate sharpened 20% and 40% checkpoints once the GPU is free, and save each
# as models/latest_<tier>pct_sharpen3_<score>of120 if it beats its baseline.
#
# Run in screen: ./evaluation/queue_sharpen.sh <restored_dir_prefix>
# Expects <prefix>_20 and <prefix>_40 from decompress.py, and candidates in
# models/candidate_<tier>pct_sharpen3. Results: logs/queue/summary.txt

set -u
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.80
export EVAL_MAX_NUM_SEQS=120

RESTORED_PREFIX=$1
OUT=logs/queue
RESULTS=evaluation/results/queue

note() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/summary.txt"; }

gpu_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1
}

# Another eval may start in the gap, so wait again before each tier.
wait_for_gpu() {
  while [ "$(gpu_used)" -gt 2000 ]; do
    sleep 30
  done
}

# tier baseline_dir baseline_score
evaluate_tier() {
  local name="sharpen3_$1pct" target="$RESULTS/sharpen3_$1pct"
  local candidate="models/candidate_$1pct_sharpen3"

  note "$name: waiting for the GPU"
  wait_for_gpu
  note "$name: evaluating"

  if ! uv run python -u evaluation/run_eval.py --model "${RESTORED_PREFIX}_$1" --benchmarks hmmt \
    --limit 120 --output-dir "$target" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto > "$OUT/$name.log" 2>&1; then
    note "$name: eval FAILED, see $OUT/$name.log"
    return
  fi

  local correct parsed
  read -r correct parsed < <(uv run python - "$target/hmmt.json" <<'PY' 2>/dev/null
import json, sys
s = json.load(open(sys.argv[1]))["summary"]
print(s["num_correct"], s["num_parsed"])
PY
  )
  note "$name: HMMT $correct/120, parsed $parsed, baseline $3/120"

  if [ "$correct" -le "$3" ]; then
    note "$name: not better, keeping $2"
    return
  fi

  local saved="models/latest_$1pct_sharpen3_${correct}of120"
  mkdir -p "$saved/evaluation"
  mv "$candidate/compressed.pt" "$saved/compressed"
  cp "$target/hmmt.json" "$saved/evaluation/hmmt.json"
  cp "$2/config.yaml" "$saved/config.yaml"
  rmdir "$candidate"
  note "$name: saved as $saved"
}

evaluate_tier 20 models/latest_20pct_53of120 53
evaluate_tier 40 models/latest_40pct_56of120 56
note "Sharpen queue finished"
