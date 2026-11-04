#!/bin/bash
# One ablation stage that needs its own QAT init: build the init with
# build_quant_init.py, KL-probe it before QAT, then run
# queue_10pct_ablation.sh (QAT build, probe, size check, HMMT).
#
# Run in screen: ./evaluation/queue_10pct_stage.sh <stage> <config> [build_quant_init options]
# The init goes to the config's qat.init_file.

set -u
set -o pipefail
cd "$(dirname "$0")/.."

STAGE=$1
CONFIG=$2
shift 2
OUT=logs/queue/ablation
RESULTS=evaluation/results/queue/ablation
PROBE=models/temp/ablation/${STAGE}_init_probe.safetensors
mkdir -p "$OUT" "$RESULTS" models/temp/ablation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

INIT=$(grep -o 'init_file: .*' "$CONFIG" | head -1 | sed 's/init_file: //')
if ! uv run python -u evaluation/build_quant_init.py --config "$CONFIG" --output "$INIT" \
  --probe "$PROBE" "$@" > "$OUT/${STAGE}_init.log" 2>&1; then
  note "$STAGE: init FAILED, see $OUT/${STAGE}_init.log"
  exit 1
fi
note "$STAGE: $(grep -a -o '\[init\] [0-9]* layers.*' "$OUT/${STAGE}_init.log")"

if uv run python -u evaluation/kl_probe.py --weights "$PROBE" --label "${STAGE}_init" \
  --output "$RESULTS/kl_probe.jsonl" > "$OUT/${STAGE}_init_probe.log" 2>&1; then
  note "$STAGE: $(grep -a -o '\[kl_probe\] {.*' "$OUT/${STAGE}_init_probe.log")"
else
  note "$STAGE: init probe FAILED, see $OUT/${STAGE}_init_probe.log"
fi
rm -f "$PROBE"

if [ "${INIT_ONLY:-0}" = 1 ]; then
  exit 0
fi
./evaluation/queue_10pct_ablation.sh "$STAGE" "$CONFIG"
