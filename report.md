# Qwen3.5-4B Compression: Project Report

CS6013, IIT Bombay. State as of 2026-11-05, 12:15 IST. Covers all work since 2026-07-31.

## 1. Summary

The goal is the highest course HMMT score at three size targets: 40%, 20% and 10% of the original text weights.

| Target | Best model | Local HMMT | Course HMMT | size_frac |
|---|---|---|---|---|
| 40% | LoRA + 8-bit GPTQ + `gate_proj` rounding + math-vocab embedding + czip + x3 logit sharpening | 69/120 (four identical runs), 67/120 in a later run | Week09 Submission01 passed `eval.sh`: 22/50 on `sample_math` (a different 50-problem set) | 0.3946 |
| 20% | LoRA + 4-bit GPTQ + math-vocab embedding + czip + x3 logit sharpening | 59 and 50/120 | Week09 Submission02 synced, `eval.sh` not run (45/120 unsharpened earlier) | 0.1976 |
| 10% | Hadamard (input side) + sequential act-order GPTQ with per-row ECQ steps + 12.5% MLP neuron pruning + 1000-step QAT at lr 1e-5 + 4-bit math-vocab embedding + czip (ablation S3) | 17/120 in two independent runs (S2 without pruning: 16/120) | Week09 Compression_10 Submission01 staged locally, not yet uploaded or pushed | 0.0989 (855.8 MB) |

The best model of each tier, and the uncompressed model, on all three benchmarks. HMMT is the course benchmark (32,000 tokens). MATH-500 (all 500, course sampling) and MMLU-Pro math (first 300, greedy) use an 8,192-token cap and are for comparing models with each other, not with published numbers.

| Model | Local HMMT | MATH-500 | MMLU-Pro math | size_frac |
|---|---|---|---|---|
| Uncompressed Qwen3.5-4B | about 52/120 (43.5 ± 4.12%) | 78.4% (392/500) | 83.3% (250/300) | 1.0 |
| 40%: 8-bit GPTQ + x3 sharpening | 69/120 | **82.8%** (414/500) | **86.7%** (260/300) | 0.3946 |
| 20%: 4-bit GPTQ + x3 sharpening | 59 and 50/120 | 80.6% (403/500) | 84.7% (254/300) | 0.1976 |
| 10%: ablation S3 | 17 and 17/120 | 63.6% (318/500) | 56.0% (168/300) | 0.0989 |

The 40% and 20% models beat the uncompressed model on both extra benchmarks, as on HMMT, which fits the gain coming from the LoRA on the model's own correct transcripts and from sharpening rather than from compression. Part of the gap may come from the 8,192-token cap: the uncompressed model parses fewer MATH-500 answers (82.4% against 88.4% for the 40% model), so it may be cut off more often. The 10% model keeps about 81% of the uncompressed model's MATH-500 score but only a third of its HMMT score, so the hardest problems are where 10% loses most.

Sharpening is kept for both tiers by decision. It multiplies every output logit by 3. Section 10 gives the strength of the evidence. The course allows any method as long as `eval.sh` passes.

The uncompressed model baseline scores is **43.5 ± 4.12%** on HMMT, about 52 ± 5 of 120. The 20% model is level with it. The 8-bit 40% model is the first to sit clearly above that spread: 69/120 (57.5%) in four identical runs and 67/120 (55.8%) in a later, different run, against an upper edge of 47.6% for the uncompressed model.

Four findings shaped the project:

1. **The loss metrics we trained on did not predict accuracy.** Lower NLL and calibration loss repeatedly came with worse scores.
2. **Pruning was the wrong direction.** About two months of SparseGPT work gave 1–2/120. Dense GPTQ with entropy coding reached the 20% size at 53/120 with no pruning.
3. **Most lost HMMT points come from responses that never finish,** not wrong answers. About 40% of responses exhaust the 32,000-token budget. When models do answer, they are right about 75% of the time.
4. **One local HMMT run is noisy.** Identical weights scored 59 and 50 at the same seed. Earlier conclusions based on small gaps need rechecking.

The repository's default recipe is now the 8-bit 40% model. Its submission passed the course `eval.sh`, but the recipe has not yet been rebuilt end to end from `default.yaml` (section 8).

The 10% tier passed its 8/120 target on Nov 5. Nine 10% QAT variants since Nov 2 had scored 0–2/120 (section 5). A cumulative ablation (Hadamard rotation, our own sequential GPTQ, per-row ECQ steps, MLP neuron pruning) reached **16/120 with ECQ (S2) and 17/120 with pruning added (S3)**, against 1/120 for every earlier stage. ECQ was the step that moved the score: S2 got 15 questions right that S1 missed and none the other way (sign test p ≈ 6e-5). MATH-500 rose from 19% to 64% over the same steps. S3 is the 10% candidate. Its `decompress.py` output matches the scored weights exactly, and its submission folder is staged, but the model is not yet uploaded and the end-to-end build from its config has not been run (section 8).

## 2. How scoring works

- **Benchmark:** 120 sample HMMT problems, with the course evaluator's prompt, scorer and sampling: temperature 1.0, top_p 0.95, top_k 20, **presence_penalty 1.5**, seed 42, 32,000 new tokens.
- **Size:** `size_frac` = text tensor GiB / 8.0585. The real budgets are 3,461 MB (40%), 1,730.6 MB (20%) and 865 MB (10%). For `.czip`, the compressed bytes are charged.
- **Stacks:** the course uses a vLLM 0.22 API server. Local evals use vLLM 0.31 in-process.
- **Earlier work used a different benchmark.** Until late October we measured MMLU-Pro math, often with 5 questions at temperature 0. Those scores do not transfer to HMMT.

## 3. Timeline

| Dates | Work | Outcome |
|---|---|---|
| Jul 31–Aug 7 | Pipeline, magnitude pruning, sparse recovery | 20% sparsity fine, 50% collapses |
| Aug 8–10 | GPTQ integration | Fixed a format bug, 4-bit works |
| Aug 27–Sep 13 | SparseGPT 2:4, custom sparse storage, INT4 embedding | Reached 20% size, score poor |
| Sep 25–Oct 7 | QAD | Lower benchmark scores |
| Oct 1–29 | LoRA on raw text | Hurt accuracy; course 12/120 at 40% |
| Oct 7–9 | AQLM adapter | Added and removed, no result recorded |
| Oct 9–10 | czip wrapper | Later key to the 20% tier |
| Oct 30 | Diagnosis, moved to HMMT, chat calibration | 45/120 at 40% |
| Oct 30–Nov 1 | Rebuilt LoRA on correct transcripts | 56/120 at 40% |
| Nov 1 | Dense GPTQ + math-vocab embedding + czip | 53/120 at 20% |
| Nov 1–2 | 10% tier: 2-bit, 3-bit, QAT, VQ, low-rank | No usable result |
| Nov 2 | Logit sharpening, sensitivity sweep, 8-bit GPTQ | Noise discovered; x3 sharpening kept for 40% and 20%; 8-bit plus sharpening reached 69/120 and became the default recipe |
| Nov 2–3 | 10%: mixed 2/4-bit GPTQ, then QAT with CE+KD, KD-heavy, longer, dead-zone | Best 2/120; the rest 0/120 |
| Nov 3 | 40% submitted; 20% submission synced | 40% passed `eval.sh` at 22/50 on `sample_math` |
| Nov 3 | QAT learning-rate diagnosis; progressive 4→3→2-bit QAT with warmup and cosine | lr 5e-5 found to damage weights; progressive scored 1/120 |
| Nov 3–4 | Removed failed-idea code (about 5,000 lines) and committed | 85 tests pass |
| Nov 4 | Mixed 2/4-bit QAT rerun with warmup and cosine lr | 1/120, KL 0.185 |
| Nov 4 | 4-bit embedding to free bytes for 482M 4-bit weights (e4) | Stopped at step 740; KL matched the 2/120 run |
| Nov 4 | 10% ablation S0–S2: lr 1e-5, Hadamard rotation, own sequential GPTQ, ECQ | Probe KL 0.319 → 0.268 → 0.248; HMMT 1/120 for S0 and S1 |
| Nov 4 | MATH-500 and MMLU-Pro math added for all 10% models | MATH-500 tracks the ablation where HMMT did not |
| Nov 5 | Ablation S2 (ECQ) and S3 (+ MLP neuron pruning); S4 (trellis) dropped after a layer test | **16/120 and 17/120**, first 10% models above target |
| Nov 5 | S3 HMMT repeat; MATH-500 and MMLU-Pro math for the best 40% and 20% models and the uncompressed model | 17/120 again; 40% 82.8% / 86.7%, 20% 80.6% / 84.7%, uncompressed 78.4% / 83.3% |
| Nov 5 | QAT init build moved into the recipe (`quant_init` config section); S3 decompression checked; Week09 Compression_10 Submission01 staged | Restored text weights identical to the scored ones; size_frac 0.0989 |

## 4. What worked

**4-bit GPTQ.** The reliable base of every result. On MMLU-Pro it cost little (0.88–0.93 against 0.90 uncompressed).

**LoRA trained on the model's own correct transcripts.** We generated 10,000 attempts with the course settings, kept 2,991 correct shortest-per-problem transcripts, and trained through the chat template with CE plus KD against the base model.

- 40% tier went from 45/120 to 56/120 locally, and from 12/120 to 56/120 on the course.
- MMLU-Pro math rose to 0.904, against 77–84/100 for the old LoRA.
- Base versus selected adapter on 300 dev problems: 179 to 186 correct, with fewer unfinished responses (32 to 22).

**Entropy coding with czip.** GPTQ's 4-bit codes deflate to about 3.5 bits, which is the difference between 37% and 20%.

**Math-vocabulary embedding.** Keeping 43,794 token rows at INT8 cut the embedding from about 1.2 GB to 100 MB. It rests on the fact that the eval only needs a math vocabulary. This is what made dense GPTQ fit 20%.

**Dropping pruning at 20%.** This one change moved the 20% tier from 1–2/120 to 45/120 on the course.

**Bit-plane code storage.** Storing codes as a zero map, a sign bit, a 2-bit magnitude and overflow bytes lets czip's deflate reach the codes' entropy. On the S1 model it was 38 MB smaller than packed nibbles (766.4 against 804.6 MB), which brought S1 under budget. `code_layout: auto` picks whichever layout is smaller.

**Paired, stage-by-stage diagnosis.** On Oct 30, measuring KL and stop-token probability at each stage showed exactly why the old LoRA failed, and ruled out the bf16 merge, GPTQ and the restore path.

## 5. What did not work

| Attempt | Result | Why |
|---|---|---|
| 50% magnitude pruning | Parse rate 0, even with recovery | Too destructive for recovery to repair |
| SparseGPT 2:4 + recovery + GPTQ | 0.2–0.6 on MMLU-Pro | Pruning plus quantization compounded damage |
| SparseGPT + INT4 embedding, 20% | Course 1/120 and 2/120 | Fit the size, lost the reasoning |
| QAD, 20 epochs | MMLU 0.52, parse 0.58 | Reasoning looked better, benchmark fell |
| Temperature scaling on SparseGPT | 0.47–0.49 vs 0.57 | No gain |
| LoRA on raw `Problem:/Solution:` text | 90 down to 84 and 77/100; course 12/120 | No chat template, `</think>` or EOS in training |
| Dense 2-bit GPTQ | 0/120, size_frac 0.0899 | Incoherent text |
| Dense 3-bit GPTQ | 20/120, size_frac 0.1612 | Coherent but wrong; too large for 10% anyway |
| 2-bit QAT, 1600 steps | 0/120, size_frac 0.0961 | Coherent text, wrong math, KL 0.41 |
| k-means VQ 1x13g8, no finetuning | 0/120, size_frac 0.0992 | Garbage output; untrained regime |
| Low-rank factorization | Ruled out on paper | Half the rank holds 78% of energy, below the 2-bit baseline |
| 3200-step QAT | Stopped at about step 1680 | KL fell only 0.02 per 200 steps, and the score gap was large |
| Plain 8-bit GPTQ for 40% | size_frac 0.4068 | 59 MB over budget |

10% attempts since Nov 2. All use 2-bit GPTQ codes with the 37 most sensitive layers at 4 bits (from the sensitivity sweep), the math-vocab embedding and czip, unless stated. Each full rebuild takes about 3 hours.

| Attempt | Local HMMT | Parsed | size | Final KL | Note |
|---|---|---|---|---|---|
| Mixed 2/4-bit GPTQ, no training | 0/120 | 14 | 855.4 MB (0.0989) | – | Incoherent, as papers predict before QAT |
| + QAT 1000 steps, CE+KD 1:1, lr 5e-5 | **2/120** | 80 | 856.5 MB (0.0990) | about 0.2 | Coherent; 94/120 close `</think>`; the math is wrong |
| + 1000 more steps, CE weight 0.2 | 0/120 | 61 | 858.1 MB | 0.18 | Unfinished rose from 26 to 62/120 |
| + 1000 more steps, CE weight 1.0 | 0/120 | 75 | 858.1 MB | 0.20–0.21 | KL flat; more steps do not help |
| Dead zone 0.67 (79% zero codes) to free bytes for 60 4-bit layers, + QAT | 0/120 | 89 | 842.4 MB (0.0974) | 0.31 | Extra zeros cost more than extra 4-bit layers gained |
| Progressive QAT 4→3→2 bits from float, peak lr 1e-5, cosine | 1/120 | 86 | 853.2 MB (0.0986) | 0.225 | KL 0.11 at 4 bits, 0.15 at 3, jumped to 0.41 at the 2-bit switch |
| Mixed QAT rerun with 20 warmup steps and cosine from 5e-5 | 1/120 | 67 | 855.7 MB | 0.185 | Lowest training KL of the constant-recipe runs, no gain |
| 4-bit embedding (52 MB instead of 100) spent on 482M 4-bit weights (49 layers), lr 5e-5 | – | – | 855.7 MB | 0.227 | Stopped at step 740: KL matched the 2/120 run (0.227 vs 0.228, steps 601–800) |

**10% ablation (Nov 4).** The user asked to combine the methods other teams reported for 8–10% at this size (per-row ECQ step, QTIP-style trellis coding for MLPs, about 12.8% MLP neuron pruning, residual vector quantization), adding one at a time. Each stage is cumulative and gets a KL probe, a size check and HMMT 120. The probe is new: KL to the uncompressed model on 8 held-out base-model transcripts (3,000–5,750 tokens, `datasets/math_transcripts/probe.jsonl`, problems not in training), via `evaluation/kl_probe.py`. All stages use QAT at peak lr 1e-5 with 20 warmup steps and cosine decay, CE+KD 1:1, 1000 steps, the 4-bit math-vocab embedding and czip.

| Stage | Adds | Probe KL before QAT | Probe KL after QAT | Train KL | Size | HMMT | Parsed |
|---|---|---|---|---|---|---|---|
| Reference: qat_mixed (2/120 run) | lr 5e-5 | – | 0.349 | about 0.2 | 856.5 MB | 2/120 | 80 |
| Reference: qat_mixed_cosine | lr 5e-5, cosine | – | 0.312 | 0.185 | 855.7 MB | 1/120 | 67 |
| S0 | lr 1e-5; 4-bit embedding; 482M weights at 4 bits, rest 2-bit | 0.730 | 0.319 | 0.177 | 855.9 MB | 1/120 | 49 |
| S1 | + two-sided Hadamard rotation, own sequential act-order GPTQ | 0.660 | 0.268 | 0.166 | 827.4 MB | 1/120 | 60 |
| S2 | + ECQ: 8-bit code range, one step per row from row Fisher, all layers; input-only rotation | 0.252 | 0.162 | 0.094 | 862.1 MB | **16/120** | 42 |
| S3 | + prune 1,152 of 9,216 MLP neurons per layer (12.5%), OBS-compensated | 0.237 | 0.164 | 0.096 | 855.8 MB | **17/120** | 45 |
| S4 | trellis coding for the important MLP weights | not built: lost to ECQ on 17 of 20 test layers (below) | | | | | |

The two extra benchmarks (MATH-500: all 500 problems, course sampling; MMLU-Pro math: first 300, greedy; both capped at 8,192 tokens):

| Model | HMMT | MATH-500 | MMLU-Pro math |
|---|---|---|---|
| qat_mixed (2/120 run) | 2/120 | 19.0% | 19.0% |
| qat_mixed_cosine | 1/120 | 27.0% | 25.7% |
| S0 | 1/120 | 30.2% | 21.0% |
| S1 | 1/120 | 38.2% | 31.0% |
| S2 | 16/120 | 60.6% | 55.3% |
| S3 | 17/120 | **63.6%** | **56.0%** |

What the ablation shows:

- **ECQ is the step that worked.** S0 and S1 lowered KL without moving HMMT, though MATH-500 rose (30% to 38%), so the gains were real but too small for HMMT to see. ECQ then took probe KL from 0.268 to 0.162 and HMMT from 1 to 16/120. Question by question, S2 solved 15 problems S1 missed and missed none S1 solved (sign test p ≈ 6e-5).
- **Pruning is a small size win, not a score win.** S3 solved 8 problems S2 missed and S2 solved 7 S3 missed, so 17 against 16 is a tie. S3 is 6.3 MB smaller at the same ECQ target, its init probed lower (0.237 against 0.252), and it is 3 points higher on MATH-500 (318 against 303 of 500, also within noise). S3 is kept as the 10% candidate because it is no worse and smaller.
- **Sequential calibration matters more than rotation.** Our own GPTQ without sequential calibration gave probe KL 1.89 (1.46 rotated) before QAT. Quantizing layer by layer from already-quantized inputs, with act-order, gave 0.710 (0.660 rotated), close to GPTQModel's 0.730.
- **ECQ needs a wide code range.** With a 4-bit range, rows that ECQ gave small steps were clipped, and `gate_proj` error rose as bytes grew. An 8-bit range with codes stored as bit planes (zero map, sign, 2-bit magnitude, overflow bytes) fixed it. Planes deflate close to the codes' entropy, while packed nibbles lose about 16% to zlib, and even plain 2-bit codes save 7% this way (1.406 to 1.303 bits per weight).
- **ECQ's size estimate is low.** Its entropy estimate missed the stored size by 3.1% with input-only rotation (790 MB target, 814.7 MB stored) and 6.4% with two-sided rotation (840.8 MB). Two-sided probed slightly better (0.245 vs 0.248) at 26 MB more, so input-only was kept and the target lowered to 776 MB.
- **RVQ lost to ECQ at equal bytes.** On blocks 3 and 14, 1x8 RVQ (1.0 bit per weight) had 1.6–16 times the weighted error of ECQ at the same bytes, and 1x12 (about 1.75 bits) lost on 7 of 8 layers by 2.7–11 times. Its one win, `gate_proj`, came against the clipped 4-bit-range ECQ described above. It is dropped.
- **Trellis coding lost to ECQ, so S4 was not built.** Rerun against the 8-bit-range ECQ at equal bytes (about 2.1 bits per weight) on all 20 layers of blocks 3, 14 and 27 (`logs/queue/ablation/compare_quantizers_ecq8bit.log`), QTIP-style trellis (12 state bits, BlockLDLQ) won only on `down_proj` of blocks 3 and 14 (0.00444 vs 0.00506, 0.00114 vs 0.00137) and on `linear_attn.out_proj` of block 14 (0.00082 vs 0.00086). It lost on block 27's `down_proj` by 2.2 times and on every attention, `gate_proj` and `up_proj` layer. A win of 12–17% on part of the MLP weights, before QAT, would also need its own storage format, and trellis codes cannot be trained by our QAT, which gave ECQ its largest drop (0.252 to 0.162). RVQ 2x8 also lost to ECQ on all 20 layers.
- **The Hadamard transform was the QAT bottleneck.** A butterfly implementation made S1 QAT 25 s/step; Kronecker factors of at most 128 applied by matmul brought it to 13.7 s/step with results equal to 1e-15.

The 10% tier remains unsolved. The target in `notes.md` is 8/120. All-in, it allows about 1.71 bits per weight. A QAT-time rate penalty toward code 0 was also built and dropped before a full run: at lr 5e-5 the codes barely move (zeros 0.6608 to 0.6610 in 40 steps), since QAT keeps GPTQ's codes almost exactly.

## 6. Surprises

**Better loss, worse accuracy.** This happened three separate times:

- SparseGPT recovery loss fell from 0.72 to 0.014 over 25 epochs, while a small smoke test scored worse than at 10 epochs.
- Old LoRA improved held-out NLL from 0.62 to 0.41 while MMLU fell from 90 to 77–84. It moved the model 6 times further from base than GPTQ did (KL 0.082 vs 0.016).
- QAD showed better-looking reasoning and lower scores.

**The same seed sometimes repeats exactly and sometimes does not.** The sharpened 20% model scored 59 and then 50 with identical text tensors, with only 1 of 120 responses matching. Baseline 20% has also scored 53 and 47. Yet all four sharpened 40% runs produced the same 120 responses, as did the last three sharpened 20% runs and the last two baseline 20% runs. All four baseline 40% runs differed. We do not know why, and it means repeat counts overstate the evidence.

**Sharpening helped most clearly at 40%.** Multiplying logits by 3 scored 59 on the 40% model, above all four baseline runs (56, 50, 54, 51), and parsed answers rose from about 69 to 78. On the 20% model the distinct results were 59 and 50, against 53, 47 and 53 for baseline, so the means are close (52.2 against 51.5 over all four runs).

**QAT's learning rate was the floor, not the bit width.** Every 10% QAT run used a constant lr of 5e-5 and settled near KL 0.2, which is why more steps never helped. Measured on 6,000-token transcripts: 4-bit RTN alone gives KL 0.05, but after 100 QAT steps at 4 bits the trained weights give 0.39–0.51 with any scales, while the original weights with the trained scales stay at 0.05. Weights had drifted about 4% rms. In a 40-step sweep, lr 1e-5 floored at about 0.10 and 2e-6 fell to 0.041, below the starting point. Warmup and cosine decay are now in the QAT code. With them, progressive QAT held 0.11 at 4 bits, so the remaining gap is the 2-bit stage itself.

**HMMT jumped once KL fell far enough.** Held-out probe KL fell from 0.349 (the 2/120 run) to 0.268 (S1) with HMMT stuck at 1/120, while MATH-500 doubled (19% to 38%). At 0.162 (S2), HMMT went to 16/120. HMMT seems to need a threshold of quality before it registers anything, and MATH-500 shows the progress below that threshold.

**Untrained ECQ beat trained S1.** The S2 init, with per-row ECQ steps and no QAT at all, probed at 0.248, below S1 after 1000 QAT steps (0.268) and far below S1's own init (0.660). The comparison is not at equal size: the S2 init's codes took 814.7 MB against S1's 766.4 MB, 6% more. Even so, a 6% byte increase is unlikely to explain a drop from 0.660 to 0.248, so how bytes are spread across rows appears to matter more than training.

**More 4-bit weights changed nothing.** Halving the embedding to 4 bits freed about 48 MB, which raised the 4-bit weights from 299M (37 layers) to 482M (49 layers). Training KL over steps 601–800 was 0.227 against 0.228 for the 2/120 run.

**Our own GPTQ was much worse until it ran layer by layer.** With Hessians taken from the uncompressed model, it gave probe KL 1.89, against 0.730 for GPTQModel on the same layers and bits. Collecting each layer's Hessian from the already-quantized layers before it gave 0.710. The difference came from calibration order, not from the rounding code.

**Rotation made codes harder to compress.** At the same 790 MB ECQ target, two-sided rotation stored 840.8 MB and input-only 814.7 MB. A likely reason, not tested: rotating the output side mixes rows that ECQ would give different steps, so the codes spread out and deflate less well. Either way, it cancels most of the small KL gain (0.245 against 0.248).

**The lower-KL 10% models finish less often.** Responses that never close `</think>` out of 120:

| Model | Peak lr | Probe KL | Unfinished | Parsed | Correct |
|---|---|---|---|---|---|
| Mixed GPTQ, no QAT | – | – | 60 | 14 | 0 |
| qat_mixed | 5e-5 | 0.349 | 26 | 80 | 2 |
| qat_mixed_cosine | 5e-5, cosine | 0.312 | 45 | 67 | 1 |
| qat_mixed_kd (CE 0.2) | 5e-5 | – | 62 | 61 | 0 |
| Progressive 4→3→2 | 1e-5, cosine | – | 26 | 86 | 1 |
| S0 | 1e-5, cosine | 0.319 | 69 | 49 | 1 |
| S1 | 1e-5, cosine | 0.268 | 60 | 60 | 1 |
| S2 | 1e-5, cosine | 0.162 | 84 | 42 | 16 |
| S3 | 1e-5, cosine | 0.164 | 77 | 45 | 17 |

S2 and S3 finish least often of all, yet get 16 of 42 and 17 of 45 parsed answers right (38%), against 1 of 60 for S1. ECQ fixed the answers, not the finishing. Unfinished responses are now the main loss at 10% too, as at 40% and 20%.

S0 and S1 are closer to the uncompressed model by KL yet leave more than half their responses unfinished, against 26 for the 2/120 run. The median response is about 70,000 characters for both. One reading: a gentler QAT run keeps the uncompressed model's long reasoning habit without the ability to bring it to an answer, while the harder lr 5e-5 run cut it short. Whatever the cause, finishing is the 10% tier's first problem, as it is at 40% and 20%, and almost no parsed answer is right (2 of 80 at best).

**Training KL understates held-out KL by about 1.7 times.** At the end of QAT, train KL was 0.177 (S0), 0.166 (S1) and 0.185 (qat_mixed_cosine), while the held-out probe gave 0.319, 0.268 and 0.312. The ranking agreed. The probe's transcripts are longer (up to 5,750 tokens) and on unseen problems.

**Synthetic tests favoured the wrong quantizer.** On Gaussian weights at about 2 bits per weight, RVQ (10.15 dB) and trellis coding (11.53 dB) beat ECQ (about 9.5 dB). On real layers, weighted by Hessian and row Fisher, RVQ lost on 7 of 8 layers. Real weights, after weighting by importance, are far from Gaussian, so only layer tests on the model decide.

**Less CE made the model stop finishing.** Lowering the CE weight to 0.2, as the reasoning-QAT papers recommend, raised unfinished responses from 26 to 62 of 120. CE on the model's own transcripts seems to be what teaches it to commit to an answer.

**A sensible-sounding model can still be useless.** 2-bit QAT writes coherent text and gets 0/120. Coherence is not a proxy for quality here.

**Sum of layers is not the whole.** Quantizing one layer at a time gives a summed KL of 0.76. All layers at once started at 6.8, so damage compounds about 9 times. Sensitivity rankings are useful, but additive budgets are not.

**Vector quantization beat 2-bit on MSE and lost on output.** It scored 8.5 dB against 6.2 dB of weight error, yet produced garbage. Without finetuning, weight error does not predict behaviour.

**Real 7-bit saves nothing under czip.** At 7.54 bits per weight it costs as much as 8-bit (7.53), because its codes are not byte aligned. Using 8-bit storage with even codes costs 6.57 bits. 8-bit output was also the first to save in two shards, which crashed the packer.

**Local beat the course on the 20% model.** 53 locally, 45 on the course, on the same weights. The 40% model matched exactly at 56. Given run-to-run noise, the gap may not mean anything.

**A 40% target was misdefined.** The handover used 3,364.67 MB, derived from the wrong total. The course formula gives 3,461 MB.

**Lossless compression alone is weak.** czip on the original model gives only size_frac 0.793.

## 7. Bugs and process lessons

- GPTQ output collapsed because `gptq_v2` tensors carried legacy metadata and got converted twice. Fixed by labelling the format.
- Pruned weights became trainable after optimizer steps. Fixed by masking gradients and re-masking after each step.
- Sparse recovery peaked above 80 GB until masks stopped being recopied (about 54 GB after).
- Vision tensors are absent because `AutoModelForCausalLM` loads the text-only class. The course's vision prefix check is also stale for this model. Neither affects the score, since eval is text-only.
- `run.sh` overwrites `logs/eval_submission.log`, which lost one validation curve.
- Backups `models_20_backup` and `models_40_backup` were deleted, and the week 06 checkpoint (49/120) no longer exists.
- QAT peaks at 72.7 GB, so a 45 GB vLLM eval cannot run beside it. QAT checkpoints every 100 steps allow resuming.
- Copying the root `default.yaml` (8-bit) into a 20% submission breaks it, because the loader reads bits from settings. The 20% submission keeps its own config.
- Code for failed ideas was removed on Nov 3: k-means VQ, SparseGPT 2:4 and sparse storage, sparse recovery and QAD, INT4 embedding, activation calibration, the CE-weight option, the dead zone, and their configs and queues. 85 tests pass; 4 transfer-learning tests fail as before (a Triton CPU-tensor issue).
- Lessons: judge on the real benchmark, change one thing at a time, and run anything close more than once.

## 8. In progress

**8-bit 40% model, now the default recipe.** `models/latest_40pct_gptq8_sharpen3_69of120` is at **size_frac 0.3946** and uses 8-bit GPTQ, 7-bit precision on `gate_proj` to fit the budget, the math-vocab embedding and x3 sharpening. It scored 69/120 in all four runs, with 88 parsed. The same model unsharpened scored 66/120 with 80 parsed. `submission/configs/default.yaml` now describes this recipe, and `code_rounding` in the recipe replaces the separate trim step.

Checked so far: the real `decompress.py` with the new default config restores the saved checkpoint on CPU with all 426 text tensors identical to the weights that were scored, and rounding the saved codes changes no bytes across the 32 `gate_proj` tensors. Week09 Compression_40 Submission01 passed the course `eval.sh` with 22/50 (accuracy 0.44, parse 0.66) on `sample_math`, a 50-problem set, so it is not comparable to the 120-problem HMMT scores. Not checked: a full `./run.sh` build after the code cleanup, and whether its model.czip size matches the earlier build. The recipe's own build order (GPTQ, sharpen, round, pack) has only been unit tested on small files. A build takes about 36 minutes and an eval about 25.

`default.yaml` now builds only this tier. The 20% and 10% recipes need their own settings. Week09 Compression_20 Submission02 uses a hand-kept 20% config (4-bit, no code rounding, x3 sharpening); its model.czip matches `models/latest_20pct_sharpen3_50of120` by sha256 and restores on CPU, but `eval.sh` has not been run on it.

**10% candidate: ablation S3.** 17/120 at 855.8 MB. Config `submission/configs/abl_s3_10pct.yaml`, compressed checkpoint `models/temp/ablation/s3` (`model.czip`), restored model `models/temp/ablation/s3_restored`.

- **The recipe now builds the QAT init.** A `quant_init` config section (rotation, ECQ, ECQ code range and byte target, pruned neurons, act-order, sequential calibration) drives `submission/compression/quant_init.py`. When `qat.init_file` is missing, QAT builds it from the merged model before training, and saves a record of the settings beside it. An existing init built with other settings is refused instead of reused. `evaluation/build_quant_init.py` is now a thin wrapper over the same code, for ablations and probes. The tests are unchanged: 85 pass, 4 transfer-learning tests fail as before. Not yet run: a full build from the S3 config (about 4.5 hours: 30 minutes of init, 3.7 hours of QAT, then packing), which would show whether the in-recipe build reproduces S3.
- **Decompression is checked.** The submission's own `decompress.py`, run on CPU from outside the repository with a fresh `HF_HOME`, restored `model.czip` in 1 minute 42 seconds. All 426 text tensors are identical to the weights that scored 17/120, as are the config, generation config, tokenizer and chat template. Only the 100 `visual` tensors differ: the checkpoint does not store them, and `eval.sh` zeroes every `visual` tensor before scoring. The course's `measure_checkpoint_bits.py` gives 0.7970 GiB of text, size_frac 0.0989.
- **Submission staged.** `CS6013/25M2573/Week09/Compression_10/Submission01` holds the same set of files as the Week09 40% and 20% submissions (code, configs, evaluation scripts, logs, tests, this report), with the S3 config as `submission/configs/default.yaml`. Still to do: upload the checkpoint to the Hugging Face repo `25M2573-Week09-Compression10-Submission01`, and commit and push the folder.
- **Repeat HMMT run: 17/120 again** (parse rate 0.400 against 0.375). It was an independent sample: only 6 of 120 responses matched the first run word for word. 11 problems were solved in both runs and 6 in each run only, and 75 responses were unfinished (77 in the first).

Possible next gains: spending S3's 9 MB of headroom, and shorter responses (77/120 unfinished).

**Why three benchmarks.** At 0–2/120, HMMT cannot tell a slightly better 10% model from a worse one, so it may be hiding real progress, which the KL drop suggests. MATH-500 is easier and has more problems, and MMLU-Pro math is multiple choice, so both should resolve differences HMMT cannot. HMMT remains the score that counts.

**Paper reviewed for 10%: Squeeze10-LLM (arXiv 2507.18073).** Post-training only, 80% of weights binarized and 20% kept at 4 bits, chosen per weight, evaluated on LLaMA perplexity and zero-shot classification. Its "1.6 bits" leaves out a 1-bit mask for which weights are 4-bit (its appendix A.3), so it really costs up to 2.6 bits per weight; even entropy-coded, the mask adds about 0.72 bits, about 2.3 in all, over our 1.71 budget. Its gains (LLaMA2-7B WikiText2 perplexity 9.96 against 5.47 at FP16) are far below what long-form math needs, given that our own 3-bit model scored only 20/120. Its staged 4-bit-then-lower idea is what progressive QAT already tested. Not adopted.

**Sharpening in the build.** `logit_sharpen.factor` in `default.yaml` is 3 and applies to dense GPTQ builds. Kept models are `models/latest_40pct_gptq8_sharpen3_69of120`, `models/latest_40pct_sharpen3_59of120` and `models/latest_20pct_sharpen3_50of120`, and the unsharpened models stay in place.

## 9. Open questions

1. **Can anything beat the uncompressed model?** Probably yes. The uncompressed model is 43.5 ± 4.12% (about 52/120). The 4-bit 40% model's 56/120 (46.7%) is inside that spread, but the sharpened 8-bit model scored 69/120 (57.5%), well above it. The gain likely comes from the LoRA and sharpening rather than compression itself.
2. **Does the LoRA gain hold up?** 45 to 56 is two single runs. The adapter was also picked as the best of six on 300 dev problems, and scores were not monotonic (186, 178, 185 for the last three), so some of that gain may be selection noise.
3. **What KL does a working model have?** 4-bit RTN gives 0.05 on the 6,000-token measure, and 10% models sit at 0.2 or above. On the held-out probe, 10% models from 0.349 down to 0.268 scored 0–2/120, and S2 and S3 at 0.162–0.164 scored 16–17/120, so the usable range starts somewhere between. Probing the 3-bit model (20/120) and a 20% model would place it more exactly.
4. **How can the 2-bit stage be made less damaging?** Progressive QAT shows 4 and 3 bits train well with a low lr, and the jump to 2 bits does not recover. Untested options: a slower or partial 2-bit switch, GRPO-style RL after KD (arXiv 2601.14888), or finetuned VQ (PV-Tuning style). The k-means VQ code was removed in the cleanup, so VQ would need rebuilding.
5. **Can responses finish sooner?** This is the largest available gain, at every tier.

## 10. Reliability of the evidence

- HMMT differences under about 10/120 from single runs should be treated as unproven, including the 40% vs 20% gap (56 vs 53). The uncompressed model's ± 4.12% is about ± 5 of 120, which fits this.
- Sharpening is not statistically proven. The 40% result of 59 is one independent sample repeated four times, so its reported sd of 0.0 is not meaningful. Question-by-question sign tests against each baseline run give p = 0.12–0.66 at 40%, and p = 0.02–0.70 at 20%. Neither tier's scores have been measured on the course stack.
- x3 sharpening acts like temperature 1/3 and divides the presence penalty by 3 through the weights, so it changes what the course's fixed sampling settings do. The course allows this. No sharpened model has been run through `eval.sh` itself.
- The 8-bit results repeat exactly: all four unsharpened runs gave 66 and all four sharpened runs gave 69, with all 120 responses identical within each set. Each is one independent sample, so the sd of 0 means nothing, and 69 against 66 is inside single-run noise. Question by question, sharpened against unsharpened 8-bit is 12 wins to 9 (sign test p = 0.66), so x3 sharpening on the 8-bit model is unproven. The 8-bit gain is better supported: the sharpened 8-bit model beats the 4-bit 40% model 23–27 wins to 8–9 against the three baseline runs compared (p = 0.002–0.011), and beats sharpened 4-bit 15 to 5 (p = 0.04).
- `runs.csv` accuracy is mostly MMLU-Pro with sample sizes that varied and were not recorded. Values like 0.2 or 0.6 are 5-question smoke tests.
- `epochs` in `runs.csv` is the configured value, not what ran.
- The week 06 result (49/120) is not in `runs.csv`. Its recipe is from recollection.
- Reasons in section 5 for the SparseGPT, QAD and pruning failures are interpretations. The diagnosis of the old LoRA and the 10% checks were measured directly.
- The 10% scores of 0, 1 and 2/120 are all inside single-run noise of each other. S2 and S3 (16, 17/120) are clearly above them (S2 against S1: 15 to 0 by question, p ≈ 6e-5) but not distinguishable from each other (8 to 7). S3 scored 17/120 in both of its two independent runs.
- The KL probe is 8 transcripts. Its per-sample values move together across stages (for example S1 is below S0 on every sample), but it is a small set, and KL has not yet predicted HMMT at this tier.
- MATH-500 and MMLU-Pro math use an 8,192-token cap, not the 32,000 of the course, to bound the time spent on looping outputs. They are for comparing models with each other, not with published numbers.
- The 10%, sharpening, 8-bit and cleanup code was committed on Nov 3–4. The ablation code (`rotation.py`, `hessian_gptq.py`, `quant_init.py`, `rvq.py`, `trellis.py`, the planes layout, the probe and MATH-500 support) is not yet committed.
