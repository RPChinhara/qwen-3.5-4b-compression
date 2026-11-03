#!/bin/bash
# 10% QAT with warmup and cosine decay, run one after another with one eval each:
#   1. progressive QAT: layers outside the high-bit list train at 4, 3, then
#      2 bits (qat.bit_schedule), peak lr 1e-5
#   2. mixed 2/4-bit QAT from the GPTQ init, as in the 2/120 run, peak lr 5e-5
#
# Run in screen: ./evaluation/queue_10pct_prog.sh
# Results: logs/queue/summary.txt, evaluation/results/queue/mixed10/

set -u
set -o pipefail
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.45
export EVAL_MAX_NUM_SEQS=120
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=logs/queue/mixed10
RESULTS=evaluation/results/queue/mixed10
WORK=models/temp/mixed10
CONFIGS=submission/configs
# The 10% limit.
MAX_BYTES=865000000
mkdir -p "$OUT" "$RESULTS" "$WORK"

note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

run() {
  # run <config> <name>: build, check size, evaluate
  rm -rf "$WORK/$2" "$WORK/$2_restored"
  if ! uv run python -u evaluation/build_with_config.py --config "$1" \
    --output "$WORK/$2" --restored "$WORK/$2_restored" > "$OUT/$2.log" 2>&1; then
    note "$2: build FAILED, see $OUT/$2.log"
    return
  fi
  bytes=$(grep -a -o "'total_bytes': [0-9]*" "$OUT/$2.log" | tail -1 | grep -o '[0-9]*$')
  note "$2: built, $bytes bytes, final $(grep -a -o 'kl [0-9.]*' "$OUT/$2.log" | tail -1)"
  if [ "$bytes" -gt "$MAX_BYTES" ]; then
    note "$2: over the 10% limit of $MAX_BYTES bytes"
  fi

  if uv run python -u evaluation/run_eval.py --model "$WORK/$2_restored" --benchmarks hmmt \
    --limit 120 --output-dir "$RESULTS/$2" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto > "$OUT/$2_eval.log" 2>&1; then
    note "$2: $(tail -n 20 "$OUT/$2_eval.log" | grep -a -o 'accuracy=.*')"
  else
    note "$2: eval FAILED, see $OUT/$2_eval.log"
  fi
}

note "cosine10 queue: starting"
run "$CONFIGS/qat_prog_10pct.yaml" qat_prog_cosine
run "$CONFIGS/qat_mixed_cosine_10pct.yaml" qat_mixed_cosine
note "cosine10 queue finished"
