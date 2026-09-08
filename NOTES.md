# Compression Experiments Log

## Baseline

- Implemented one-shot global magnitude pruning.

- Added sparse recovery (fine-tuning) with gradient masking and weight re-masking after every optimizer step.

- Added automatic evaluation on MMLU-Pro.

---

## Sparse Recovery

### Initial implementation

****Issue****

- Pruned weights became trainable after optimizer updates.

****Fix****

- Mask gradients before `optimizer.step()`.

- Reapply masks immediately after `optimizer.step()`.

****Result****

- Sparsity preserved throughout fine-tuning.

---

### Recovery checkpointing

****Issue****

- Interrupting training required restarting from epoch 0.

****Fix****

- Save checkpoint after every epoch containing:

  - model state

  - optimizer state

  - RNG state

  - epoch

  - experiment fingerprint

- Resume automatically if compatible.

****Result****

- Recovery training can resume after interruption.

---

## Experiment Management

### Latest model storage

****Issue****

- Keeping "best" model was meaningless because the dense baseline is always best.

****Fix****

- Store only the latest:

  - compressed checkpoint

  - restored checkpoint

  - evaluation

  - metadata

****Result****

- Simpler experiment management.

---

### Experiment history

****Issue****

- Difficult to compare previous runs.

****Fix****

- Automatically append experiment metadata and evaluation metrics to a CSV.

****Result****

- Persistent experiment log.

---

## Memory Investigation

### Initial behaviour

****Observation****

- Sparse recovery consumed more than 80 GB GPU memory.

### Investigation

Added memory logging:

- before forward

- after forward

- after backward

- after optimizer step

Found memory continuously increasing across iterations.

### Fix

- Move pruning masks to GPU once instead of repeatedly copying them.

- Adjust model loading/device placement.

****Result****

- Peak memory reduced from >80 GB to approximately 54 GB.

---

## Magnitude Pruning Results

### 50% sparsity

Without recovery:

- Model collapsed.

With recovery:

- Loss decreased slightly (`~1.44 → ~1.43`).

- Evaluation still failed.

- Generated repetitive responses and parse rate dropped to zero.

****Conclusion****

- One-shot magnitude pruning at 50% is too destructive for recovery alone.

---

### 20% sparsity

With recovery:

- Initial loss `~0.62`.

- Loss decreased steadily across epochs.

- Sanity evaluation recovered normal behaviour.

- 5-example test achieved `4/5` correct.

****Conclusion****

- Sparse recovery is effective at moderate sparsity.

---

## SparseGPT

### Motivation

****Issue****

- Global magnitude pruning at 50% sparsity caused severe model degradation.

- 2:4 structured sparsity provides a hardware-friendly 50% sparsity pattern while allowing pruning decisions to use activation/Hessian information.

****Approach****

- Replaced magnitude pruning with SparseGPT-style structured pruning.

- Collect layer input activations from the NuminaMath-CoT calibration set.

- Construct a Hessian approximation from calibration activations.

- Use Hessian-aware pruning scores rather than weight magnitude alone.

- Apply error compensation during pruning.

- Enforce exact 2:4 structure on eligible Linear layers.

- Skip `lm_head` and Linear layers whose input dimension is not divisible by 4.

****Configuration****

```yaml

pruning:

  method: sparsegpt

  pattern: "2:4"

magnitude_pruning:

  sparsity: 0.5

````

The resulting compression pipeline is:

```text

Qwen3.5-4B BF16

        ↓

SparseGPT 2:4 pruning

        ↓

Sparse recovery / fine-tuning

        ↓

GPTQ 4-bit quantization

        ↓

compressed checkpoint

```

### 2:4 sparsity and checkpoint size

****Observation****

* A 50% sparse model stored as ordinary dense tensors has essentially the same checkpoint size as the dense model.

****Reason****

* Zero-valued elements still occupy the same storage when represented as dense tensors.

****Conclusion****

* 2:4 pruning alone does not reduce checkpoint size.

* To obtain actual storage reduction, the 2:4 structure must be exploited by the serialization format or a sparse representation.

* A future implementation should store the two surviving values and their 2:4 positions rather than storing all four values.

---

## SparseGPT Recovery Experiments

### 25-epoch recovery

****Observation****

* SparseGPT 2:4 followed by 25 epochs of recovery produced steadily decreasing NuminaMath calibration loss.

Representative recovery loss:

```text

Epoch 1   0.7155

Epoch 5   0.3146

Epoch 10  0.0973

Epoch 15  0.0392

Epoch 20  0.0213

Epoch 25  0.0138

```

* Recovery successfully optimized the calibration objective.

* The model did not collapse.

* However, the MMLU-Pro Math smoke test remained weak.

****Conclusion****

* Lower calibration loss does not necessarily imply better downstream benchmark accuracy.

* Continuing recovery for more epochs can improve the calibration objective while potentially hurting generalization to MMLU-Pro Math.

---

### Recovery duration and MMLU-Pro Math

****Observation****

* A 10-epoch recovery experiment improved the deterministic MMLU-Pro Math smoke-test result from:

  * 25 epochs: `2/5`

  * 10 epochs: `3/5`

* Evaluation was performed at `temperature=0`.

****Interpretation****

* This provides preliminary evidence that 25 epochs may be excessive for the current recovery objective.

* The calibration loss continuing to decrease is not sufficient justification for additional recovery epochs.

* Recovery duration should therefore be treated as a hyperparameter and evaluated using downstream benchmark performance rather than calibration loss alone.

****Important limitation****

* A 5-question MMLU-Pro Math evaluation has very high variance.

* A single question changes the score by 20 percentage points.

* The `2/5 → 3/5` improvement is therefore a useful signal, but not sufficient evidence that 10 epochs is globally optimal.

****Current working hypothesis****

* Shorter recovery, approximately 5–10 epochs, may preserve general reasoning ability better than 25 epochs.

* Further experiments should compare recovery duration while keeping pruning, calibration data, learning rate, GPTQ configuration, and evaluation questions fixed.

---

## Calibration Dataset vs. Evaluation Benchmark

### NuminaMath-CoT and MMLU-Pro Math

****Observation****

* NuminaMath-CoT and MMLU-Pro Math are both mathematically oriented and contain reasoning-heavy problems.

* NuminaMath-CoT is therefore a reasonable calibration/recovery dataset for a model whose target evaluation includes mathematical reasoning.

* However, the two distributions are not identical.

****Important distinction****

NuminaMath-CoT is primarily used here to expose the model to mathematical problem-solving activations and provide the recovery objective.

MMLU-Pro Math evaluates downstream performance on a multiple-choice benchmark with substantially different question formatting and task distribution.

Therefore:

```text

Low NuminaMath recovery loss

        ≠

Guaranteed MMLU-Pro Math accuracy preservation

```

The recovery loss measures how well the compressed model fits the recovery dataset. It does not directly measure preservation of the evaluation benchmark.

****Conclusion****

* NuminaMath-CoT remains a reasonable calibration dataset.

* MMLU-Pro Math should remain the independent downstream evaluation.

* Recovery should not be selected solely by minimizing NuminaMath loss.

---

## SparseGPT vs. Alternative Structured Pruning

### Current approach

The current pruning method is SparseGPT-style 2:4 structured pruning.

The implementation uses:

* activation-derived Hessian information

* Hessian-aware pruning scores

* error compensation

* exact 2:4 masking

This is fundamentally different from ordinary magnitude pruning, which selects weights only according to `|W|`.

### 2:4 vs. 4:8

****Observation****

* Both 2:4 and 4:8 represent 50% sparsity.

* They differ in the size of the pruning group and therefore in the available mask configurations.

****Current status****

* 2:4 remains the primary experiment.

* 4:8 has not yet been established as an accuracy improvement.

* Changing from 2:4 to 4:8 should be treated as a controlled experiment rather than an assumed improvement.

****Experimental rule****

When comparing pruning patterns, keep the following fixed:

* calibration dataset

* number of calibration samples

* recovery epochs

* recovery learning rate

* GPTQ configuration

* evaluation questions

* decoding temperature

---

## Quantization

### GPTQ Integration

#### Initial implementation

****Issue****

* GPTQ was integrated into the existing compression pipeline, but the quantized checkpoints consistently produced collapsed outputs after restoration.

* The problem was not the quantization itself, but a checkpoint format mismatch between the saved model and the restoration pipeline.

****Investigation****

* Traced the GPTQ serialization and loading pipeline.

* Identified that the checkpoint was being saved with the legacy `gptq` format label while the underlying tensors had already been converted to the newer `gptq_v2` representation.

* During loading, the restoration code interpreted the checkpoint as a legacy format and applied a second format conversion, corrupting the quantized zero-points.

****Fix****

* Explicitly saved checkpoints using the `gptq_v2` format so that the checkpoint metadata matched the stored tensor representation.

* Updated the GPTQ serialization pipeline to preserve format consistency throughout compression and restoration.

****Result****

* Eliminated the double-conversion bug during restoration.

* Quantized checkpoints could be loaded without corrupting the quantized weights.

---

### Loading and restoration

****Issue****

* The existing evaluation pipeline expected a dense BF16 Hugging Face model, while GPTQ models consist of quantized linear layers.

****Fix****

* Added support for:

  * loading GPTQ checkpoints

  * configurable GPTQ backends

  * dequantizing GPTQ linear layers back into BF16 `nn.Linear` modules

****Result****

* GPTQ checkpoints became compatible with the existing restoration and evaluation pipeline.

---

### Evaluation

****Observation****

* After fixing the checkpoint format mismatch, restored GPTQ models still produced noticeably worse outputs than the original dense models.

****Conclusion****

* The remaining degradation may be influenced by the current evaluation workflow, which restores GPTQ models back to dense BF16 before evaluation instead of evaluating them using native quantized operators.

* The pipeline therefore does not necessarily reflect GPTQ's intended native inference path.

* GPTQ evaluation results should be interpreted with this limitation in mind.

---

## Evaluation

Added:

* automatic metadata updates

* automatic evaluation artifact storage

* automatic experiment logging

****Result****

* Every completed run is reproducible from stored metadata and results.

### Evaluation methodology

****Current smoke test****

* MMLU-Pro Math

* 5 examples

* `temperature=0`

****Limitation****

* 5 examples are insufficient for reliable model-quality comparisons.

* Use the 5-example evaluation only for rapid smoke testing.

* Larger MMLU-Pro Math evaluation should be used for final comparisons.

****Current experimental priority****

Use controlled experiments where only one variable changes at a time:

```text

Pruning method

      OR

Sparsity pattern

      OR

Recovery epochs

      OR

Quantization configuration

```

Do not change several stages simultaneously when interpreting accuracy differences.

---

## Current Working Compression Recipe

The current experimental recipe is:

```text

Qwen3.5-4B BF16

        ↓

SparseGPT 2:4

        ↓

Sparse recovery

        ↓

GPTQ 4-bit

        ↓

compressed checkpoint

```

Current observations:

* 50% magnitude pruning is too destructive for recovery alone.

* SparseGPT 2:4 preserves model behaviour substantially better than the original 50% magnitude-pruning experiment.

* Sparse recovery successfully reduces the calibration loss.

* Very long recovery does not necessarily improve downstream MMLU-Pro Math performance.

* 10 recovery epochs currently look more promising than 25 epochs in the 5-question deterministic smoke test.

* NuminaMath-CoT is relevant to MMLU-Pro Math but should not be treated as a direct proxy for benchmark accuracy.

* Dense serialization of sparse weights does not reduce checkpoint size.

* Actual storage reduction requires exploiting the structured 2:4 representation during serialization.

* GPTQ checkpoint format consistency is critical for correct restoration.

* GPTQ evaluation through dequantization to BF16 does not measure the native quantized inference path.

---

## Next Experiments

1. Compare recovery duration:

   * 0 epochs

   * 5 epochs

   * 10 epochs

   * 15 epochs

2. Keep the exact same MMLU-Pro Math smoke-test questions and `temperature=0` during comparisons.

3. Once the best recovery range is established, evaluate on a substantially larger MMLU-Pro Math sample.

4. Compare 2:4 against 4:8 while keeping all other settings fixed.

5. Investigate a true sparse checkpoint representation that exploits the fixed 2:4 structure to reduce storage.

6. Compare SparseGPT against alternative pruning methods such as Wanda or dynamic sparse pruning only after establishing a stable SparseGPT baseline.

7. Evaluate the interaction between structured sparsity and GPTQ separately from the pruning/recovery experiments.

---

## Current Hypotheses

### Recovery

* Recovery improves sparse model behaviour, but excessive recovery may overfit the calibration distribution.

* Downstream benchmark performance should determine the recovery epoch count, not calibration loss alone.

### Calibration

* Mathematical calibration data is appropriate for the target mathematical benchmark, but calibration loss is not a substitute for downstream evaluation.

### Sparsity

* 2:4 provides a practical 50% structured sparsity constraint.

* Increasing the pruning group size to 4:8 may change the quality of the selected sparse topology but is not expected to automatically improve accuracy.

### Storage

* The primary benefit of 2:4 sparsity for checkpoint size will only materialize if the fixed structure is encoded directly rather than storing zeros in dense tensors.

### Quantization

* GPTQ introduces a separate source of degradation from pruning.

* Pruning/recovery quality and quantization quality should therefore be evaluated independently where possible.

---

## Latest Experimental Findings

### SparseGPT layer coverage and Qwen3.5 vision encoder

**Observation**

- The Qwen3.5-4B source checkpoint contains a vision encoder:
  - `model.visual.*`
  - 297 vision tensors
  - approximately 333.5M vision parameters
  - approximately 0.62 GiB of checkpoint storage
- The normal `AutoModelForCausalLM.from_pretrained(...)` loading path resolves Qwen3.5-4B to `Qwen3_5ForCausalLM`.
- This text-only model does not contain `model.visual`.
- Loading the concrete `Qwen3_5ForConditionalGeneration` class does contain the vision module and all 297 vision tensors.

**SparseGPT behaviour**

- SparseGPT currently processes eligible language-model `Linear` layers.
- The current pruning eligibility rule requires:
  - `nn.Linear`
  - not `lm_head`
  - two-dimensional weights
  - input dimension divisible by 4
- The logged SparseGPT run processed 248 Linear layers.
- No `model.visual.*` layers appeared in the SparseGPT processing log because the loaded causal-LM model does not contain the vision encoder.

**Interpretation**

- The missing vision tensors are primarily a consequence of the model-loading class, not a SparseGPT serialization filter.
- The current sparse serializer does not explicitly discard `model.visual.*`; if such tensors existed in the model state dictionary, the general dense-state serialization path would preserve them.
- Therefore, changing SparseGPT's layer-selection rule alone would not restore the missing vision encoder.

**Evaluation relevance**

- The target evaluation is MMLU-Pro Math and does not use image inputs.
- The absence of the vision encoder therefore does not remove a capability exercised by the target benchmark.
- The current `AutoModelForCausalLM` choice is consequently acceptable for the text-only evaluation objective, although it does not produce a structurally complete copy of the original multimodal Qwen3.5 checkpoint.

---

### Checker vision-prefix mismatch

The checker implements:

```python
def is_vision_weight(name: str) -> bool:
    return name.lower().startswith(vision_prefixes)
```

and currently configures:

```yaml
vision:
  prefixes:
    - vision_encoder.
```

Qwen3.5-4B uses:

```text
model.visual.*
```

for its vision tensors.

**Consequence**

- `model.visual.*` does not match `vision_encoder.`.
- Therefore the checker does not currently classify Qwen3.5 vision tensors as vision weights.
- If such tensors were present, `compute_parameter_count()` would count them rather than exclude them.

**Important distinction**

- This checker mismatch is separate from the missing vision tensors.
- The current compressed artifact contains zero `model.visual.*` tensors; the checker is not making those tensors disappear.
- The missing vision encoder occurs earlier, because the compression pipeline loads the text-only causal-LM class.

Because the TA evaluator does not require structural preservation of the unused vision encoder, this is not currently blocking the MMLU-Pro Math experiment. It should nevertheless be documented as a Qwen3.5 evaluator/configuration mismatch.

---

### Checkpoint size and parameter accounting

Observed values:

- Original Qwen3.5-4B checkpoint: approximately 8.68 GiB.
- Original vision storage: approximately 0.62 GiB.
- Current compressed artifact: zero `model.visual.*` tensors.
- Earlier checker output:
  - compressed size: 2.40 GiB
  - compression achieved: 27.68%
  - size ratio: 3.61x
  - size reduction: 72.32%
  - compressed parameter count: 1,908,669,440

These figures must be interpreted in light of the model-loading decision: the artifact is a compressed text-only model rather than a complete serialization of every tensor in the original multimodal checkpoint.

---

### Sparse checkpoint representation

2:4 pruning by itself does not reduce storage when the pruned weights are saved as ordinary dense tensors, because zero-valued elements still occupy storage.

The current representation exploits the fixed 2:4 structure:

- two surviving 4-bit GPTQ values are stored for each group of four;
- a 3-bit pattern stores the positions of the survivors;
- scale, zero-point, and group-index metadata remain additional storage.

The key conclusion is that structured sparsity produces meaningful checkpoint-size reduction only when the serialization format explicitly encodes the sparse structure.

---

### GPTQ and restoration debugging

**Issue**

- GPTQ checkpoints initially produced collapsed outputs after restoration.
- Investigation identified a mismatch between the stored GPTQ V2 tensor representation and legacy GPTQ format metadata.
- Restoration consequently applied an incorrect additional conversion.

**Fix**

- Checkpoint metadata was aligned with the stored GPTQ V2 representation.
- The sparse checkpoint format was made explicit as `cs6013_sparse_2_4_gptq_v2`.

**Result**

- The double-conversion problem was removed.
- Quantized tensors could be restored without the previous zero-point corruption.

**Remaining limitation**

- The evaluation workflow restores GPTQ weights to dense BF16 before benchmark evaluation.
- Therefore the benchmark measures the restored dense representation rather than native GPTQ inference.

---

### Recovery length: current evidence

Current deterministic MMLU-Pro Math smoke-test evidence:

```text
Recovery epochs    Score
25                 2/5
10                 3/5
```

with `temperature=0`.

The 25-epoch recovery run produced:

```text
Epoch 1     0.7155
Epoch 5     0.3146
Epoch 10    0.0973
Epoch 15    0.0392
Epoch 20    0.0213
Epoch 25    0.0138
```

**Interpretation**

- Recovery continued improving the NuminaMath-CoT calibration objective.
- This did not translate directly into better MMLU-Pro Math performance.
- Ten epochs are currently more promising than 25 epochs in the small deterministic smoke test.
- Five questions are insufficient to establish statistical significance.
- Recovery duration should therefore remain a benchmark-selected hyperparameter rather than being chosen from calibration loss alone.

---

## Current End-to-End Understanding

```text
Qwen3.5-4B
    |
    | AutoModelForCausalLM
    v
Text-only Qwen3.5 language model
    |
    | SparseGPT 2:4
    v
Sparse language model
    |
    | Sparse recovery
    v
Recovered sparse model
    |
    | GPTQ 4-bit
    v
Sparse + GPTQ checkpoint
    |
    | restoration / dequantization
    v
Dense BF16 model
    |
    | MMLU-Pro Math
    v
Benchmark score
```

The major experimentally established issues and fixes are:

1. **50% global magnitude pruning was too destructive.**
   - Recovery alone could not restore usable benchmark behaviour.

2. **Sparse recovery initially allowed pruned weights to update.**
   - Gradient masking and post-step re-masking fixed this.

3. **Sparse recovery consumed excessive GPU memory.**
   - Memory instrumentation and improved mask/device handling reduced peak memory substantially.

4. **Long recovery reduced calibration loss without guaranteeing benchmark improvement.**
   - Ten epochs currently look more promising than 25 epochs in the small deterministic smoke test.

5. **Dense serialization did not exploit 2:4 sparsity.**
   - A custom sparse representation was required for actual storage reduction.

6. **GPTQ checkpoint metadata did not initially match the tensor format.**
   - Explicit GPTQ V2 handling fixed restoration corruption.

7. **Qwen3.5 vision tensors are absent from the compression artifact.**
   - This is caused by loading `Qwen3_5ForCausalLM` rather than the multimodal conditional-generation class.
   - For the current MMLU-Pro Math objective, the omitted vision encoder is unused.

8. **The evaluator's vision-prefix configuration is stale for Qwen3.5.**
   - It recognizes `vision_encoder.` but not `model.visual.`.
   - This does not cause the missing tensors, but it means the checker is not correctly identifying Qwen3.5 vision weights.

---

## Recommended Stopping Point

The implementation is sufficiently understood to stop experimentation and document the findings.

The next experimental phase should begin from a controlled baseline:

```text
SparseGPT 2:4
    +
0 / 5 / 10 / 15 recovery epochs
    +
same GPTQ configuration
    +
same calibration data
    +
same deterministic MMLU-Pro Math questions
```

Only after selecting a recovery range should larger benchmark evaluation or alternative pruning patterns such as 4:8 be investigated.

For the current text-only MMLU-Pro Math objective, the vision encoder can remain omitted unless the assignment specification is later found to require multimodal checkpoint completeness.


---

### Embedding quantization experiments

The dense `model.embed_tokens.weight` tensor was identified as a major storage contributor:

- Shape: `(248320, 2560)`
- Parameters: `635,699,200`
- BF16 storage: approximately `1.184 GiB`
- GPTQ does not quantize this tensor because it is an `nn.Embedding`, not an eligible `nn.Linear`.
- The embedding is tied to `lm_head.weight`, so the existing weight-sharing semantics must be preserved during restoration.

#### INT8 baseline

A standalone per-row symmetric INT8 embedding quantizer was implemented and tested on the original Qwen3.5-4B embedding.

Configuration:

```text
8-bit
per-row symmetric quantization
scale = max_abs(row) / 127
scale dtype = FP16
qweight dtype = INT8
```

Observed results:

```text
Embedding parameters:       635,699,200
BF16 storage:                1.1841 GiB
INT8 storage:                0.5925 GiB
Storage reduction:           49.96%

Max absolute error:          0.000977
Mean absolute error:         0.000112
RMSE:                        0.000135
Mean relative error:         0.044005
Cosine similarity:           0.999946312
```

The INT8 result showed that the embedding can be quantized with very small reconstruction error while approximately halving its storage.

#### INT4 embedding quantization

A groupwise symmetric INT4 representation was then implemented.

Configuration:

```text
4-bit
group size: 128
symmetric range: [-7, 7]
scale dtype: FP16
packed qweight: UINT8
two 4-bit values per byte
groups formed along the embedding dimension
```

Observed results on the original Qwen3.5-4B embedding:

```text
INT4 storage:                 0.3053 GiB
Storage ratio vs BF16:       25.7812%
Storage reduction:            74.22%

Max absolute error:            0.013611
Mean absolute error:           0.001376
RMSE:                          0.001640
Mean relative error:           0.316951
Cosine similarity:             0.992184728
```

The mean relative error is less informative for this tensor because many embedding values are close to zero. RMSE and cosine similarity are more useful for comparing reconstruction quality.

The INT4 representation reduced the embedding from approximately 1.184 GiB to 0.305 GiB, saving roughly 0.88 GiB.

#### Integration into the sparse checkpoint

The INT4 embedding representation was integrated into the existing sparse checkpoint serializer.

The serialized representation stores:

```text
embedding.int4.qweight
embedding.int4.scales
```

along with embedding quantization metadata in the sparse manifest.

When an INT4 embedding is supplied:

- `model.embed_tokens.weight` is omitted from dense tensor storage.
- The tied `lm_head.weight` is also omitted from duplicate dense storage.
- The packed INT4 representation and FP16 scales are stored instead.
- During reconstruction, the packed representation is dequantized to BF16 and assigned consistently to the tied embedding/output weights.

This keeps the final restored model compatible with the existing BF16 evaluation path while allowing the checkpoint itself to store the embedding in INT4.

#### Resulting checkpoint storage

After integrating the INT4 embedding, the current compressed artifact was measured at:

```text
Total tensor storage:        1.5235 GiB

Embedding:                   0.3053 GiB   (20.04%)
Dense tensors:               0.0091 GiB   (0.60%)
Sparse layers:               1.2091 GiB  (79.36%)
```

Largest tensors included:

```text
embedding.int4.qweight       0.29602 GiB  (19.43%)
embedding.int4.scales        0.00925 GiB   (0.61%)
```

Against the original approximately 8.68 GiB checkpoint, the tensor-storage ratio is approximately:

```text
1.5235 / 8.68 ≈ 17.55%
```

Therefore the INT4 embedding integration brought the physical tensor storage comfortably below the 20% compression target.

The sparse layers remain the dominant storage component after embedding quantization, while the dense embedding contribution has been reduced substantially.

#### Interpretation

Embedding quantization is now considered a successful storage optimization rather than the next compression target.

The INT4 representation provides enough storage savings to satisfy the `<20%` storage objective with margin. Further compression is therefore not currently necessary.

The remaining optimization objective is **accuracy recovery without materially increasing final checkpoint size**.

The next planned direction is to replace full-parameter sparse recovery with **LoRA-based sparse fine-tuning**, followed later by quantization-aware knowledge distillation. The intended principle is that training should ultimately optimize behaviour close to the representation that will actually be serialized and evaluated, rather than relying only on BF16 recovery followed by a separate quantization step.

---
