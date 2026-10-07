# Experiment Notes

## 1. Completed Experiments

### 1.1 QAD — 20 Epochs
- **Status:** Completed
- **Dataset:** —
- **Method:** QAD
- **Training:** 20 epochs
- **Observations:**
  - Better reasoning ability.
  - Accuracy on **MMLU-Pro-Math** decreased.
  - Parse rate on **MMLU-Pro-Math** decreased.
- **Conclusion:** Better reasoning, but with a trade-off in benchmark accuracy and parse rate.

---

## 2. Current / Planned Experiments

### 2.1 Transfer Learning — NuminaMath-1.5
- **Status:** Planned / In Progress
- **Dataset:** NuminaMath-1.5
- **Data:** 100k proportionate stratified samples
- **Objective:** Evaluate whether transfer learning on the better-quality dataset improves performance.
- **Notes:**
  - Use proportionate stratified sampling.
  - Compare against the current baseline.

### 2.2 GPTQ — 2-bit Quantization
- **Status:** Planned
- **Method:** GPTQ
- **Target:** 2-bit quantization
- **Objective:** Evaluate accuracy and compression trade-offs.
- **Metrics:**
  - MMLU-Pro-Math accuracy
  - Parse rate
  - Model size / compression ratio
  - Reasoning performance

### 2.3 AQLM — 2-bit Quantization
- **Status:** Planned
- **Method:** AQLM
- **Target:** 2-bit quantization
- **Objective:** Compare against GPTQ at the same compression level.
- **Metrics:**
  - MMLU-Pro-Math accuracy
  - Parse rate
  - Model size / compression ratio
  - Reasoning performance

### 2.4 Embedding Quantization
- **Status:** Conditional
- **Trigger:** If the **20% compression target** is not achieved.
- **Method:** Quantize embeddings in addition to model weights.
- **Objective:** Determine whether embedding quantization can achieve the required compression target.
- **Notes:** Evaluate the additional accuracy degradation introduced by embedding quantization.

### 2.5 Quantization-Aware Training (QAT)
- **Status:** Planned
- **Method:** QAT
- **Objective:** Determine whether QAT recovers accuracy lost through post-training quantization.
- **Framework:** ModelOpt, if applicable.
- **Comparison:**
  - PTQ vs. QAT
  - GPTQ vs. QAT
  - AQLM vs. QAT
- **Metrics:**
  - MMLU-Pro-Math accuracy
  - Parse rate
  - Reasoning performance
  - Compression ratio