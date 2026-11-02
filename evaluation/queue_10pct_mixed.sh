#!/bin/bash
# Mixed 2/4-bit 10% model: smoke test, GPTQ on the model's own traces, an eval,
# then QAT started from those GPTQ weights, and a second eval.
#
# Run in screen: ./evaluation/queue_10pct_mixed.sh
# Results: logs/queue/summary.txt, evaluation/results/queue/mixed10/

set -u
set -o pipefail
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.80
export EVAL_MAX_NUM_SEQS=120
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=logs/queue/mixed10
RESULTS=evaluation/results/queue/mixed10
WORK=models/temp/mixed10
CONFIGS=submission/configs
mkdir -p "$OUT" "$RESULTS" "$WORK"

note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

gpu_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1
}

wait_for_gpu() {
  while pgrep -f "evaluation/queue_gptq8_sharpen[.]sh" > /dev/null || [ "$(gpu_used)" -gt 2000 ]; do
    sleep 30
  done
}

build() {
  # build <config> <name>
  wait_for_gpu
  rm -rf "$WORK/$2" "$WORK/$2_restored"
  if ! uv run python -u evaluation/build_with_config.py --config "$1" \
    --output "$WORK/$2" --restored "$WORK/$2_restored" > "$OUT/$2.log" 2>&1; then
    note "$2: build FAILED, see $OUT/$2.log"
    exit 1
  fi
  note "$2: built, $(grep -a -o '\[size\].*' "$OUT/$2.log" | tail -1)"
}

export_init() {
  # export_init <config> <name> <init_file>
  if ! uv run python -u evaluation/export_gptq_init.py --checkpoint "$WORK/$2" \
    --config "$1" --output "$3" > "$OUT/$2_export.log" 2>&1; then
    note "$2: export FAILED, see $OUT/$2_export.log"
    exit 1
  fi
  note "$2: $(grep -a -o '\[init\].*' "$OUT/$2_export.log")"
}

evaluate() {
  # evaluate <name>
  wait_for_gpu
  if uv run python -u evaluation/run_eval.py --model "$WORK/$1_restored" --benchmarks hmmt \
    --limit 120 --output-dir "$RESULTS/$1" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto > "$OUT/$1_eval.log" 2>&1; then
    note "$1: $(tail -n 20 "$OUT/$1_eval.log" | grep -a -o 'accuracy=.*')"
  else
    note "$1: eval FAILED, see $OUT/$1_eval.log"
  fi
}

sed -e 's/^  samples: 512/  samples: 2/' -e 's/^  max_length: 4096/  max_length: 64/' \
  "$CONFIGS/gptq_mixed_10pct.yaml" > "$CONFIGS/smoke_gptq_10pct.yaml"
sed -e 's/^  samples: 512/  samples: 2/' -e 's/^  max_length: 4096/  max_length: 64/' \
  -e 's/^  max_steps: 1000/  max_steps: 2/' -e 's/^  save_every_steps: 100/  save_every_steps: 2/' \
  -e 's#models/temp/qat_mixed#models/temp/qat_smoke#' \
  -e 's#models/temp/gptq_mixed_init.safetensors#models/temp/smoke_init.safetensors#' \
  "$CONFIGS/qat_mixed_10pct.yaml" > "$CONFIGS/smoke_qat_10pct.yaml"

note "mixed10 queue: smoke test starting"
rm -rf models/temp/qat_smoke
build "$CONFIGS/smoke_gptq_10pct.yaml" smoke_gptq
export_init "$CONFIGS/smoke_gptq_10pct.yaml" smoke_gptq models/temp/smoke_init.safetensors
build "$CONFIGS/smoke_qat_10pct.yaml" smoke_qat
rm -rf models/temp/qat_smoke models/temp/smoke_init.safetensors "$WORK"/smoke_*
rm -f "$CONFIGS/smoke_gptq_10pct.yaml" "$CONFIGS/smoke_qat_10pct.yaml"
note "mixed10 queue: smoke test passed"

build "$CONFIGS/gptq_mixed_10pct.yaml" gptq_mixed
export_init "$CONFIGS/gptq_mixed_10pct.yaml" gptq_mixed models/temp/gptq_mixed_init.safetensors
evaluate gptq_mixed

build "$CONFIGS/qat_mixed_10pct.yaml" qat_mixed
evaluate qat_mixed
note "mixed10 queue finished"
