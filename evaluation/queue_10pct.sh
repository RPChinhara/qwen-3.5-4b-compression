#!/bin/bash
# Follow-up experiments for the 10% tier, run one after another. Waits for a
# running ./run.sh, so it is safe to start while the baseline is going. Each
# step logs to logs/queue/ and a failure does not stop the later steps.
#
#   1. Logit sharpening on the 20% model and on the 1600-step QAT model
#   2. Per-layer sensitivity sweep
#   3. QAT resumed to 3200 steps, then sharpening on its result
#
# Run in screen: ./evaluation/queue_10pct.sh
# Results: logs/queue/summary.txt

set -u
cd "$(dirname "$0")/.."

export MAX_CONCURRENCY=120
export EVAL_GPU_MEMORY_UTILIZATION=0.80
export EVAL_MAX_NUM_SEQS=120
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CONFIG=submission/configs/default.yaml
OUT=logs/queue
RESULTS=evaluation/results/queue
WORK=$(mktemp -d /tmp/queue_10pct_XXXXXXXX)
BASELINE=models/latest_10pct_vq_1x13g8
QAT_LONG=models/latest_10pct_qat3200
QAT_1600_RESTORED=/tmp/eval_submission_Du102Azj/restored_hf
mkdir -p "$OUT" "$RESULTS"

note() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/summary.txt"; }

score() {
  uv run python - "$1/hmmt.json" <<'PY' 2>/dev/null
import json, sys
s = json.load(open(sys.argv[1]))["summary"]
print(f"HMMT {s['num_correct']}/{s['num_examples']}, parsed {s['num_parsed']}")
PY
}

# restored_dir factor name
evaluate_sharpened() {
  local variant="$WORK/$3" target="$RESULTS/$3"

  if ! uv run python evaluation/sharpen_logits.py \
    --source "$1" --output "$variant" --factor "$2" > "$OUT/$3.log" 2>&1; then
    note "$3: sharpening FAILED, see $OUT/$3.log"
    return
  fi

  if uv run python -u evaluation/run_eval.py --model "$variant" --benchmarks hmmt \
    --limit 120 --output-dir "$target" --batch-size 1 --max-new-tokens 32000 \
    --dtype bfloat16 --device-map auto >> "$OUT/$3.log" 2>&1; then
    note "$3: $(score "$target")"
  else
    note "$3: eval FAILED, see $OUT/$3.log"
  fi

  rm -rf "$variant"
}

newest_restored() {
  ls -dt /tmp/eval_submission_*/restored_hf 2>/dev/null | head -1
}

note "Waiting for the running evaluation to finish"
while pgrep -f "evaluation.eval_submission|evaluation/run_eval.py" > /dev/null; do
  sleep 30
done

if [ ! -e "$BASELINE" ]; then
  cp -a models/latest "$BASELINE"
  cp logs/run_summary.txt logs/eval_submission.log "$BASELINE/"
fi
note "Baseline result: $(tr '\n' ' ' < logs/run_summary.txt)"

# --- 1. Logit sharpening ------------------------------------------------------
if uv run python decompress.py --checkpoint_path models/latest_20pct_53of120/compressed/compressed.pt \
  --output_path "$WORK/restored_20pct" > "$OUT/restore_20pct.log" 2>&1; then
  evaluate_sharpened "$WORK/restored_20pct" 2 sharpen_20pct_x2
  evaluate_sharpened "$WORK/restored_20pct" 3 sharpen_20pct_x3
  rm -rf "$WORK/restored_20pct"
else
  note "20% restore FAILED, see $OUT/restore_20pct.log"
fi

evaluate_sharpened "$QAT_1600_RESTORED" 2 sharpen_qat1600_x2

# --- 2. Sensitivity -----------------------------------------------------------
if uv run python -u evaluation/layer_sensitivity.py \
  --output "$RESULTS/layer_sensitivity.json" > "$OUT/sensitivity.log" 2>&1; then
  note "Sensitivity done: $RESULTS/layer_sensitivity.json"
else
  note "Sensitivity FAILED, see $OUT/sensitivity.log"
fi

# --- 3. Longer QAT ------------------------------------------------------------
cp "$CONFIG" "$WORK/default.yaml"

uv run python - "$CONFIG" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
for old, new in (
    ('"lora_finetune+vq_1x13g8+math_vocab_embedding+czip"', '"lora_finetune+qat_2bit_3200+math_vocab_embedding+czip"'),
    ("qat:\n  enabled: False", "qat:\n  enabled: True"),
    ("vector_quant:\n  enabled: True", "vector_quant:\n  enabled: False"),
    ("max_steps: 1600", "max_steps: 3200"),
):
    assert text.count(old) == 1, old
    text = text.replace(old, new)
path.write_text(text)
PY

if [ $? -eq 0 ] && ./run.sh > "$OUT/qat_long.log" 2>&1; then
  QAT_RESTORED=$(newest_restored)
  cp -a models/latest "$QAT_LONG"
  cp logs/run_summary.txt logs/eval_submission.log "$QAT_LONG/"
  note "QAT 3200 result: $(tr '\n' ' ' < logs/run_summary.txt)"
  evaluate_sharpened "$QAT_RESTORED" 2 sharpen_qat3200_x2
else
  note "QAT 3200 FAILED, see $OUT/qat_long.log and logs/eval_submission.log"
fi

cp "$WORK/default.yaml" "$CONFIG"
note "Queue finished; $CONFIG restored"
