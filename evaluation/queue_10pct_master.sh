#!/bin/bash
# 10% ablation, S2 and S3, plus MATH-500 / MMLU-Pro math for every model.
#
# Phase 1 (fits together: eval ~45 GB, init build ~20 GB):
#   MATH-500 + MMLU-Pro math for the existing models, beside the S2 and S3
#   init builds (input-only rotation, ECQ at 776 MB; S3 adds pruning).
# Phase 2 (QAT needs ~72 GB, so one job at a time):
#   S2 QAT, probe, HMMT, MATH-500, MMLU-Pro; then the same for S3.
#
# Run in screen: ./evaluation/queue_10pct_master.sh
set -u
cd "$(dirname "$0")/.."
W=models/temp/ablation

./evaluation/queue_multibench.sh \
  qat_mixed=models/temp/mixed10/qat_mixed_restored \
  qat_mixed_cosine=models/temp/mixed10/qat_mixed_cosine_restored \
  s0=$W/s0_restored \
  s1=$W/s1_restored &
EVALS=$!

# Input-only: two-sided overshot its target by 6.4% (vs 3.1%) for about the
# same KL (0.245 at 840.8 MB vs 0.248 at 814.7 MB).
ROT="--rotate --input-only"
COMMON="--ecq --sequential --act-order --target-mb ${TARGET:-776} --cache $W/hessians_fisher.pt"
INIT_ONLY=1 ./evaluation/queue_10pct_stage.sh s2 submission/configs/abl_s2_10pct.yaml $ROT $COMMON
sed "s|abl_s2_init|abl_s3_init|; s|models/temp/abl_s2\$|models/temp/abl_s3|; s|hadamard_ecq_per_row|hadamard_ecq_per_row_mlp_prune1152|" \
  submission/configs/abl_s2_10pct.yaml > submission/configs/abl_s3_10pct.yaml
INIT_ONLY=1 ./evaluation/queue_10pct_stage.sh s3 submission/configs/abl_s3_10pct.yaml $ROT $COMMON --prune-neurons 1152

wait $EVALS

for stage in s2 s3; do
  ./evaluation/queue_10pct_ablation.sh $stage submission/configs/abl_${stage}_10pct.yaml
  ./evaluation/queue_multibench.sh $stage=$W/${stage}_restored
done
