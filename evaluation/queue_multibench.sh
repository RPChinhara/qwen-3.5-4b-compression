#!/bin/bash
# MATH-500 (all 500, course sampling) and MMLU-Pro math (first 300, greedy)
# for each <label>=<restored model dir>, so gains that HMMT is too hard to show
# still register. HMMT 120 is run elsewhere (queue_10pct_ablation.sh).
# Both use an 8192-token cap to bound the time spent on looping outputs.
#
# ./evaluation/queue_multibench.sh qat_mixed=models/temp/mixed10/qat_mixed_restored ...
# Results: logs/queue/summary.txt, evaluation/results/queue/multibench/<label>/

set -u
set -o pipefail
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.45
export EVAL_MAX_NUM_SEQS=120

OUT=logs/queue/multibench
RESULTS=evaluation/results/queue/multibench
mkdir -p "$OUT" "$RESULTS"
note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

for item in "$@"; do
  label=${item%%=*}
  model=${item#*=}
  common=(--model "$model" --output-dir "$RESULTS/$label" --batch-size 120 --max-new-tokens 8192 \
    --dtype bfloat16 --device-map auto)
  if uv run python -u evaluation/run_eval.py "${common[@]}" --benchmarks math500 \
    > "$OUT/${label}_math500.log" 2>&1 \
    && uv run python -u evaluation/run_eval.py "${common[@]}" --benchmarks mmlu_pro \
    --mmlu-categories math --limit 300 > "$OUT/${label}_mmlu.log" 2>&1; then
    note "$label: $(grep -a -o '\[math500\] accuracy=.*' "$OUT/${label}_math500.log"); $(grep -a -o '\[mmlu_pro\] accuracy=.*' "$OUT/${label}_mmlu.log")"
  else
    note "$label: multibench FAILED, see $OUT/${label}_*.log"
  fi
done
