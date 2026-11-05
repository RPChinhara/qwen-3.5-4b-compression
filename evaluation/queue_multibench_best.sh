#!/bin/bash
# Restore the best 40% and 20% models, then run MATH-500 and MMLU-Pro math on
# them (queue_multibench.sh). The 10% best (ablation S3) already has both.
#
# Run in screen: ./evaluation/queue_multibench_best.sh
set -u
cd "$(dirname "$0")/.."
W=models/temp/multibench
mkdir -p "$W" logs/queue/multibench
note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }

restore() {  # <label> <compressed dir> <config>
  [ -f "$W/$1_restored/model.safetensors" ] && return 0
  uv run python -u - "$2" "$W/$1_restored" "$3" > "logs/queue/multibench/$1_restore.log" 2>&1 <<'PY'
import sys
from submission.compression.recipe import CompressionRecipe
compressed, restored, config = sys.argv[1:]
CompressionRecipe.from_default_config(config).restore("Qwen/Qwen3.5-4B", compressed, restored)
PY
}

# The saved 40% config.yaml has a removed vector_quant section; default.yaml
# is the same recipe (rebuild checked byte-identical on 2026-11-04).
restore p40_gptq8_sharpen3 models/latest_40pct_gptq8_sharpen3_69of120/compressed submission/configs/default.yaml \
  || note "p40_gptq8_sharpen3: restore FAILED"
restore p20_sharpen3 models/latest_20pct_sharpen3_50of120/compressed models/latest_20pct_sharpen3_50of120/config.yaml \
  || note "p20_sharpen3: restore FAILED"

./evaluation/queue_multibench.sh p40_gptq8_sharpen3=$W/p40_gptq8_sharpen3_restored p20_sharpen3=$W/p20_sharpen3_restored
