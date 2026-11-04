#!/bin/bash
# One stage of the 10% ablation: build from a config, KL probe on dev
# transcripts, size check, then HMMT.
#
# Run in screen: ./evaluation/queue_10pct_ablation.sh <stage> <config>
# Results: logs/queue/summary.txt, evaluation/results/queue/ablation/

set -u
set -o pipefail
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.45
export EVAL_MAX_NUM_SEQS=120
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

STAGE=$1
CONFIG=$2
OUT=logs/queue/ablation
RESULTS=evaluation/results/queue/ablation
WORK=models/temp/ablation
# The 10% limit.
MAX_BYTES=865000000
mkdir -p "$OUT" "$RESULTS" "$WORK"

note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

rm -rf "$WORK/$STAGE" "$WORK/${STAGE}_restored"
if ! uv run python -u evaluation/build_with_config.py --config "$CONFIG" \
  --output "$WORK/$STAGE" --restored "$WORK/${STAGE}_restored" > "$OUT/$STAGE.log" 2>&1; then
  note "$STAGE: build FAILED, see $OUT/$STAGE.log"
  exit 1
fi
bytes=$(grep -a -o "'total_bytes': [0-9]*" "$OUT/$STAGE.log" | tail -1 | grep -o '[0-9]*$')
note "$STAGE: built, $bytes bytes, final $(grep -a -o 'kl [0-9.]*' "$OUT/$STAGE.log" | tail -1)"
if [ "$bytes" -gt "$MAX_BYTES" ]; then
  note "$STAGE: over the 10% limit of $MAX_BYTES bytes"
fi

if uv run python -u evaluation/kl_probe.py --model "$WORK/${STAGE}_restored" --label "$STAGE" \
  --output "$RESULTS/kl_probe.jsonl" > "$OUT/${STAGE}_probe.log" 2>&1; then
  note "$STAGE: $(grep -a -o '\[kl_probe\] {.*' "$OUT/${STAGE}_probe.log")"
else
  note "$STAGE: probe FAILED, see $OUT/${STAGE}_probe.log"
fi

if uv run python -u evaluation/run_eval.py --model "$WORK/${STAGE}_restored" --benchmarks hmmt \
  --limit 120 --output-dir "$RESULTS/$STAGE" --batch-size 1 --max-new-tokens 32000 \
  --dtype bfloat16 --device-map auto > "$OUT/${STAGE}_eval.log" 2>&1; then
  note "$STAGE: $(tail -n 20 "$OUT/${STAGE}_eval.log" | grep -a -o 'accuracy=.*')"
else
  note "$STAGE: eval FAILED, see $OUT/${STAGE}_eval.log"
fi
