#!/bin/bash
# After both S2 inits are probed: pick the lower-KL rotation (input-only s2
# or two-sided s2b), rebuild it at a corrected byte target, run QAT and HMMT,
# then S3 (same settings plus MLP neuron pruning).
#
# Run in screen after the s2init screen ends: ./evaluation/queue_10pct_s2s3.sh
set -u
cd "$(dirname "$0")/.."
note() { echo "[$(date '+%F %T')] $*" | tee -a logs/queue/summary.txt; }
kl() { grep -a "\"label\": \"$1_init\"" logs/queue/summary.txt | tail -1 | grep -o '"kl": [0-9.]*' | grep -o '[0-9.]*$'; }

# ECQ's entropy estimate came out 3.1% under the deflated planes (790 -> 814.7 MB);
# 776 MB lands codes near 800 MB, total near 861 MB. Two-sided came out 6.4%
# over (790 -> 840.8 MB), so it needs about 752. STAGE=s2 or s2b forces a choice.
TARGET=${TARGET:-776}
A=$(kl s2); B=$(kl s2b)
if [ "${STAGE:-}" = s2 ] || [ "${STAGE:-}" = s2b ]; then
  [ "$STAGE" = s2b ] && ROT="--rotate" || ROT="--rotate --input-only"
elif [ -n "$B" ] && python3 -c "import sys; sys.exit(not $B < $A)"; then
  STAGE=s2b; ROT="--rotate"
else
  STAGE=s2; ROT="--rotate --input-only"
fi
note "s2: input-only kl $A, two-sided kl ${B:-none}; using $STAGE at target $TARGET MB"
COMMON="--ecq --sequential --act-order --target-mb $TARGET --cache models/temp/ablation/hessians_fisher.pt"
./evaluation/queue_10pct_stage.sh "$STAGE" "submission/configs/abl_${STAGE}_10pct.yaml" $ROT $COMMON

sed "s|abl_${STAGE}_init|abl_s3_init|; s|models/temp/abl_${STAGE}\$|models/temp/abl_s3|; s|hadamard_ecq_per_row|hadamard_ecq_per_row_mlp_prune1152|" \
  "submission/configs/abl_${STAGE}_10pct.yaml" > submission/configs/abl_s3_10pct.yaml
./evaluation/queue_10pct_stage.sh s3 submission/configs/abl_s3_10pct.yaml $ROT $COMMON --prune-neurons 1152
