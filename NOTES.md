# NOTES.md

# Compression Experiments Log

## Baseline
- Implemented one-shot global magnitude pruning.
- Added sparse recovery (fine-tuning) with gradient masking and weight re-masking after every optimizer step.
- Added automatic evaluation on MMLU-Pro.

---

## Sparse Recovery

### Initial implementation
**Issue**
- Pruned weights became trainable after optimizer updates.

**Fix**
- Mask gradients before `optimizer.step()`.
- Reapply masks immediately after `optimizer.step()`.

**Result**
- Sparsity preserved throughout fine-tuning.

---

### Recovery checkpointing
**Issue**
- Interrupting training required restarting from epoch 0.

**Fix**
- Save checkpoint after every epoch containing:
  - model state
  - optimizer state
  - RNG state
  - epoch
  - experiment fingerprint
- Resume automatically if compatible.

**Result**
- Recovery training can resume after interruption.

---

## Experiment Management

### Latest model storage
**Issue**
- Keeping "best" model was meaningless because the dense baseline is always best.

**Fix**
- Store only the latest:
  - compressed checkpoint
  - restored checkpoint
  - evaluation
  - metadata

**Result**
- Simpler experiment management.

---

### Experiment history
**Issue**
- Difficult to compare previous runs.

**Fix**
- Automatically append experiment metadata and evaluation metrics to a CSV.

**Result**
- Persistent experiment log.

---

## Memory Investigation

### Initial behaviour
**Observation**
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

**Result**
- Peak memory reduced from >80 GB to ~54 GB.

---

## Magnitude Pruning Results

### 50% sparsity

Without recovery:
- Model collapsed.

With recovery:
- Loss decreased slightly (~1.44 → ~1.43).
- Evaluation still failed.
- Generated repetitive responses and parse rate dropped to zero.

**Conclusion**
- One-shot magnitude pruning at 50% is too destructive for recovery alone.

---

### 20% sparsity

With recovery:
- Initial loss ~0.62.
- Loss decreased steadily across epochs.
- Sanity evaluation recovered normal behaviour.
- 5-example test achieved 4/5 correct.

**Conclusion**
- Sparse recovery is effective at moderate sparsity.

---

## Quantization

### GPTQ Integration

#### Initial implementation

**Issue**

- GPTQ was integrated into the existing compression pipeline, but the quantized checkpoints consistently produced collapsed outputs after restoration.
- The problem was not the quantization itself, but a checkpoint format mismatch between the saved model and the restoration pipeline.

**Investigation**

- Traced the GPTQ serialization and loading pipeline.
- Identified that the checkpoint was being saved with the legacy `gptq` format label while the underlying tensors had already been converted to the newer `gptq_v2` representation.
- During loading, the restoration code interpreted the checkpoint as a legacy format and applied a second format conversion, corrupting the quantized zero-points.

**Fix**

- Explicitly saved checkpoints using the `gptq_v2` format so that the checkpoint metadata matched the stored tensor representation.
- Updated the GPTQ serialization pipeline to preserve format consistency throughout compression and restoration.

**Result**

- Eliminated the double-conversion bug during restoration.
- Quantized checkpoints could be loaded without corrupting the quantized weights.

---

#### Loading and restoration

**Issue**

- The existing evaluation pipeline expected a dense BF16 Hugging Face model, while GPTQ models consist of quantized linear layers.

**Fix**

- Added support for:
  - loading GPTQ checkpoints,
  - configurable GPTQ backends,
  - dequantizing GPTQ linear layers back into BF16 `nn.Linear` modules.

**Result**

- GPTQ checkpoints became compatible with the existing restoration and evaluation pipeline.

---

#### Evaluation

**Observation**

- After fixing the checkpoint format mismatch, restored GPTQ models still produced noticeably worse outputs than the original dense models.

**Conclusion**

- The remaining degradation is attributable to the current evaluation workflow, which restores GPTQ models back to dense BF16 before evaluation instead of evaluating them using native quantized operators.
- The pipeline therefore does not reflect GPTQ's intended inference path, making it unsuitable for accurately measuring GPTQ performance.



## Checkpoint Size

**Observation**
- 50% sparse model produced essentially the same checkpoint size as the dense model.

**Reason**
- Dense tensors containing zeros occupy the same storage as dense tensors containing non-zero values.

**Conclusion**
- Sparsity alone does not reduce checkpoint size.
- Sparse tensor serialization is required.

---

## Evaluation

Added:
- automatic metadata updates
- automatic evaluation artifact storage
- automatic experiment logging

Result:
- Every completed run is reproducible from stored metadata and results.