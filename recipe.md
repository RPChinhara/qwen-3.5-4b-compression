# Compression Recipes

Best recipe per size tier for Qwen3.5-4B. `size_frac` is text-tensor GiB / 8.0585; for `model.czip` the compressed bytes are charged. HMMT is the 120 sample problems with course sampling.

| Tier | Config | size_frac | Local HMMT | MATH-500 | MMLU-Pro math |
|---|---|---|---|---|---|
| Uncompressed | none | 1.0 | about 52/120 | 78.4% | 83.3% |
| 40% | `submission/configs/default.yaml` | 0.3946 | 69/120 | 82.8% | 86.7% |
| 20% | default.yaml with `gptq.bits: 4`, `code_rounding` off | 0.1976 | 59 and 50/120 | 80.6% | 84.7% |
| 10% | `submission/configs/abl_s3_10pct.yaml` | 0.0989 | 17 and 17/120 | 63.6% | 56.0% |

## Shared steps (all tiers)

1. **LoRA on the model's own correct transcripts.** About 10,000 attempts generated with course settings, 2,991 shortest correct ones kept (`datasets/math_transcripts/train.jsonl`). Trained through the chat template with CE + KD against the base model (`train_lora.py`), checkpoint picked with `evaluation/select_adapter.py` (step 1000), then merged.
2. **Chat calibration.** GPTQ calibrates on the eval prompt plus a full assistant turn, not raw text.
3. **Math-vocabulary embedding.** Only 43,794 token rows are kept (NuminaMath top 20k, transcripts, specials, ASCII); the rest are zeroed. The embedding drops from about 1.2 GB to 100 MB at INT8 (52 MB at 4-bit).
4. **czip storage.** All tensors go into `model.czip`, which is DEFLATE-compressed, so code entropy is what gets charged rather than nominal bits.

## 40%

LoRA → **8-bit GPTQ** (group 128) → `mlp.gate_proj` codes rounded to 7-bit precision (`code_rounding`, needed to get from 0.4068 under 0.40) → INT8 math-vocab embedding → **x3 logit sharpening** (output logits multiplied by 3, folded into the final norm weight) → czip.

## 20%

The same pipeline with **4-bit GPTQ** and no code rounding. Entropy coding brings the 4-bit codes down to about 3.5 bits, which together with the vocab embedding fits 20% with **no pruning**. x3 sharpening is kept.

## 10% (ablation S3)

LoRA → QAT init built by `submission/compression/quant_init.py`:

- **Input-side Hadamard rotation** of each linear layer.
- **Sequential, act-order GPTQ**, where each layer's Hessian comes from the already-quantized layers before it.
- **ECQ:** an 8-bit code range with one fp16 step per row, set at equal rate-distortion slope from row Fisher information and sized to a 776 MB code budget. This step moved HMMT from 1 to 16/120.
- **MLP neuron pruning:** 1,152 of 9,216 neurons per layer, with OBS compensation.

Then **QAT** for 1000 steps (CE + KD 1:1, lr 1e-5, 20 warmup steps, cosine decay), 4-bit math-vocab embedding, codes stored as bit planes or packed nibbles (whichever deflates smaller), then czip. No logit sharpening.

Dropped at 10%: plain 2/3-bit GPTQ, 2-bit QAT, k-means VQ, RVQ, trellis (QTIP) coding, low-rank factorization (see `report.md` section 5).

## Build and restore

```bash
./run.sh                                     # builds from submission/configs/default.yaml
python decompress.py --model_name Qwen/Qwen3.5-4B \
  --checkpoint_path <compressed> --output_path <restored>
```

The 10% recipe has not yet been rebuilt end to end from its config (about 4.5 h). The scored S3 model was built in ablation steps, and its restored weights match the scored ones.
