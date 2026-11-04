# Qwen3.5-4B Compression: Project Report

CS6013, IIT Bombay. State as of 2026-11-04, 00:30 IST. Covers all work since 2026-07-31.

## 1. Summary

The goal is the highest course HMMT score at three size targets: 40%, 20% and 10% of the original text weights.

| Target | Best model | Local HMMT | Course HMMT | size_frac |
|---|---|---|---|---|
| 40% | LoRA + 8-bit GPTQ + `gate_proj` rounding + math-vocab embedding + czip + x3 logit sharpening | 69/120 (four identical runs), 67/120 in a later run | Week09 Submission01 passed `eval.sh`: 22/50 on `sample_math` (a different 50-problem set) | 0.3946 |
| 20% | LoRA + 4-bit GPTQ + math-vocab embedding + czip + x3 logit sharpening | 59 and 50/120 | Week09 Submission02 synced, `eval.sh` not run (45/120 unsharpened earlier) | 0.1976 |
| 10% | Mixed 2/4-bit GPTQ + 1000-step QAT | 2/120 at best | Not submitted | 0.0990 |

Sharpening is kept for both tiers by decision. It multiplies every output logit by 3. Section 10 gives the strength of the evidence. The course allows any method as long as `eval.sh` passes.

The uncompressed model baseline scores is **43.5 ± 4.12%** on HMMT, about 52 ± 5 of 120. The 20% model is level with it. The 8-bit 40% model is the first to sit clearly above that spread: 69/120 (57.5%) in four identical runs and 67/120 (55.8%) in a later, different run, against an upper edge of 47.6% for the uncompressed model.

Four findings shaped the project:

1. **The loss metrics we trained on did not predict accuracy.** Lower NLL and calibration loss repeatedly came with worse scores.
2. **Pruning was the wrong direction.** About two months of SparseGPT work gave 1–2/120. Dense GPTQ with entropy coding reached the 20% size at 53/120 with no pruning.
3. **Most lost HMMT points come from responses that never finish,** not wrong answers. About 40% of responses exhaust the 32,000-token budget. When models do answer, they are right about 75% of the time.
4. **One local HMMT run is noisy.** Identical weights scored 59 and 50 at the same seed. Earlier conclusions based on small gaps need rechecking.

The repository's default recipe is now the 8-bit 40% model. Its submission passed the course `eval.sh`, but the recipe has not yet been rebuilt end to end from `default.yaml` (section 8).

The 10% tier is still short of its 8/120 target. Seven 10% QAT variants since Nov 2 scored 0–2/120 (section 5). The main new lesson is that QAT's learning rate set a damage floor that hid every other change (section 6).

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
| Nov 4 | Mixed 2/4-bit QAT rerun with warmup and cosine lr | Running |

## 4. What worked

**4-bit GPTQ.** The reliable base of every result. On MMLU-Pro it cost little (0.88–0.93 against 0.90 uncompressed).

**LoRA trained on the model's own correct transcripts.** We generated 10,000 attempts with the course settings, kept 2,991 correct shortest-per-problem transcripts, and trained through the chat template with CE plus KD against the base model.

- 40% tier went from 45/120 to 56/120 locally, and from 12/120 to 56/120 on the course.
- MMLU-Pro math rose to 0.904, against 77–84/100 for the old LoRA.
- Base versus selected adapter on 300 dev problems: 179 to 186 correct, with fewer unfinished responses (32 to 22).

**Entropy coding with czip.** GPTQ's 4-bit codes deflate to about 3.5 bits, which is the difference between 37% and 20%.

**Math-vocabulary embedding.** Keeping 43,794 token rows at INT8 cut the embedding from about 1.2 GB to 100 MB. It rests on the fact that the eval only needs a math vocabulary. This is what made dense GPTQ fit 20%.

**Dropping pruning at 20%.** This one change moved the 20% tier from 1–2/120 to 45/120 on the course.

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

The 10% tier remains unsolved. The target in `notes.md` is 8/120. All-in, it allows about 1.71 bits per weight. A QAT-time rate penalty toward code 0 was also built and dropped before a full run: at lr 5e-5 the codes barely move (zeros 0.6608 to 0.6610 in 40 steps), since QAT keeps GPTQ's codes almost exactly.

## 6. Surprises

**Better loss, worse accuracy.** This happened three separate times:

- SparseGPT recovery loss fell from 0.72 to 0.014 over 25 epochs, while a small smoke test scored worse than at 10 epochs.
- Old LoRA improved held-out NLL from 0.62 to 0.41 while MMLU fell from 90 to 77–84. It moved the model 6 times further from base than GPTQ did (KL 0.082 vs 0.016).
- QAD showed better-looking reasoning and lower scores.

**The same seed sometimes repeats exactly and sometimes does not.** The sharpened 20% model scored 59 and then 50 with identical text tensors, with only 1 of 120 responses matching. Baseline 20% has also scored 53 and 47. Yet all four sharpened 40% runs produced the same 120 responses, as did the last three sharpened 20% runs and the last two baseline 20% runs. All four baseline 40% runs differed. We do not know why, and it means repeat counts overstate the evidence.

**Sharpening helped most clearly at 40%.** Multiplying logits by 3 scored 59 on the 40% model, above all four baseline runs (56, 50, 54, 51), and parsed answers rose from about 69 to 78. On the 20% model the distinct results were 59 and 50, against 53, 47 and 53 for baseline, so the means are close (52.2 against 51.5 over all four runs).

**QAT's learning rate was the floor, not the bit width.** Every 10% QAT run used a constant lr of 5e-5 and settled near KL 0.2, which is why more steps never helped. Measured on 6,000-token transcripts: 4-bit RTN alone gives KL 0.05, but after 100 QAT steps at 4 bits the trained weights give 0.39–0.51 with any scales, while the original weights with the trained scales stay at 0.05. Weights had drifted about 4% rms. In a 40-step sweep, lr 1e-5 floored at about 0.10 and 2e-6 fell to 0.041, below the starting point. Warmup and cosine decay are now in the QAT code. With them, progressive QAT held 0.11 at 4 bits, so the remaining gap is the 2-bit stage itself.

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

**10% tier, mixed QAT with warmup and cosine lr.** `qat_mixed_cosine_10pct.yaml` reruns the 2/120 recipe (GPTQ start, CE+KD 1:1, 1000 steps) with 20 warmup steps and cosine decay from 5e-5. At step 630 on Nov 4, 00:24, KL is about 0.20, the same as the constant-lr run, so a large gain is unlikely. Its score will appear as `qat_mixed_cosine:` in `logs/queue/summary.txt`, due about 02:00.

**Paper reviewed for 10%: Squeeze10-LLM (arXiv 2507.18073).** Post-training only, 80% of weights binarized and 20% kept at 4 bits, chosen per weight, evaluated on LLaMA perplexity and zero-shot classification. Its "1.6 bits" leaves out a 1-bit mask for which weights are 4-bit (its appendix A.3), so it really costs up to 2.6 bits per weight; even entropy-coded, the mask adds about 0.72 bits, about 2.3 in all, over our 1.71 budget. Its gains (LLaMA2-7B WikiText2 perplexity 9.96 against 5.47 at FP16) are far below what long-form math needs, given that our own 3-bit model scored only 20/120. Its staged 4-bit-then-lower idea is what progressive QAT already tested. Not adopted.

**Sharpening in the build.** `logit_sharpen.factor` in `default.yaml` is 3 and applies to dense GPTQ builds. Kept models are `models/latest_40pct_gptq8_sharpen3_69of120`, `models/latest_40pct_sharpen3_59of120` and `models/latest_20pct_sharpen3_50of120`, and the unsharpened models stay in place.

## 9. Open questions

1. **Can anything beat the uncompressed model?** Probably yes. The uncompressed model is 43.5 ± 4.12% (about 52/120). The 4-bit 40% model's 56/120 (46.7%) is inside that spread, but the sharpened 8-bit model scored 69/120 (57.5%), well above it. The gain likely comes from the LoRA and sharpening rather than compression itself.
2. **Does the LoRA gain hold up?** 45 to 56 is two single runs. The adapter was also picked as the best of six on 300 dev problems, and scores were not monotonic (186, 178, 185 for the last three), so some of that gain may be selection noise.
3. **What KL does a working model have?** 4-bit RTN gives 0.05 on the 6,000-token measure, and 10% models sit at 0.2 or above. Measuring 3-bit (20/120) on the same measure would show where a usable model starts. KL has not predicted HMMT here, so only HMMT counts.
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
- The 10% scores of 0, 1 and 2/120 are all inside single-run noise of each other. No 10% variant is proven better than another.
- The 10%, sharpening, 8-bit and cleanup code was committed on Nov 3–4.
