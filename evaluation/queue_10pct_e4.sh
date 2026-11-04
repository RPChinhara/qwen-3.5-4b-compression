#!/bin/bash
# Mixed 2/4-bit 10% model with the kept embedding rows at 4 bits. The ~48 MB
# that frees moves 183M more weights to 4 bits (high_bit_layers_10pct_e4.json,
# 482M in all). Smoke test, GPTQ on the model's own traces, then QAT started
# from those GPTQ weights, and an eval.
#
# Run in screen: ./evaluation/queue_10pct_e4.sh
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

build() {
  # build <config> <name>
  rm -rf "$WORK/$2" "$WORK/$2_restored"
  if ! uv run python -u evaluation/build_with_config.py --config "$1" \
    --output "$WORK/$2" --restored "$WORK/$2_restored" > "$OUT/$2.log" 2>&1; then
    note "$2: build FAILED, see $OUT/$2.log"
    exit 1
  fi
  bytes=$(grep -a -o "'total_bytes': [0-9]*" "$OUT/$2.log" | tail -1 | grep -o '[0-9]*$')
  note "$2: built, $bytes bytes, final $(grep -a -o 'kl [0-9.]*' "$OUT/$2.log" | tail -1)"
  if [ "$bytes" -gt "$MAX_BYTES" ]; then
    note "$2: over the 10% limit of $MAX_BYTES bytes"
  fi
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
  if uv run python -u evaluation/run_eval.py --model "$WORK/$1_restored" --benchmarks hmmt \
    --limit 120 --output-dir "$RESULTS/$1" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto > "$OUT/$1_eval.log" 2>&1; then
    note "$1: $(tail -n 20 "$OUT/$1_eval.log" | grep -a -o 'accuracy=.*')"
  else
    note "$1: eval FAILED, see $OUT/$1_eval.log"
  fi
}

sed -e 's/^  samples: 512/  samples: 2/' -e 's/^  max_length: 4096/  max_length: 64/' \
  "$CONFIGS/gptq_mixed_e4_10pct.yaml" > "$CONFIGS/smoke_gptq_10pct.yaml"
sed -e 's/^  samples: 512/  samples: 2/' -e 's/^  max_length: 4096/  max_length: 64/' \
  -e 's/^  max_steps: 1000/  max_steps: 2/' -e 's/^  save_every_steps: 100/  save_every_steps: 2/' \
  -e 's#models/temp/qat_mixed_e4#models/temp/qat_smoke#' \
  -e 's#models/temp/gptq_mixed_e4_init.safetensors#models/temp/smoke_init.safetensors#' \
  "$CONFIGS/qat_mixed_e4_10pct.yaml" > "$CONFIGS/smoke_qat_10pct.yaml"

note "e4 queue: smoke test starting"
rm -rf models/temp/qat_smoke
build "$CONFIGS/smoke_gptq_10pct.yaml" smoke_gptq
export_init "$CONFIGS/smoke_gptq_10pct.yaml" smoke_gptq models/temp/smoke_init.safetensors
build "$CONFIGS/smoke_qat_10pct.yaml" smoke_qat
rm -rf models/temp/qat_smoke models/temp/smoke_init.safetensors "$WORK"/smoke_*
rm -f "$CONFIGS/smoke_gptq_10pct.yaml" "$CONFIGS/smoke_qat_10pct.yaml"
note "e4 queue: smoke test passed"

build "$CONFIGS/gptq_mixed_e4_10pct.yaml" gptq_mixed_e4
export_init "$CONFIGS/gptq_mixed_e4_10pct.yaml" gptq_mixed_e4 models/temp/gptq_mixed_e4_init.safetensors

build "$CONFIGS/qat_mixed_e4_10pct.yaml" qat_mixed_e4
evaluate qat_mixed_e4
note "e4 queue finished"
