# PROJECT_NOTES.md

# Efficient AI (CS6013) – Project Notes

**Author:** Rudra  
**Course:** CS6013 – Efficient AI  
**Base Model:** Qwen/Qwen3.5-4B  
**Primary Goal:** Develop an effective model compression recipe that minimizes checkpoint size while preserving mathematical reasoning performance.

---

# 1. Project Overview

This repository is for the CS6013 Efficient AI course project.

The objective is **not** simply to compress a model, but to develop a **compression recipe** that can be iteratively improved over the semester.

Evaluation focuses on:

- checkpoint memory
- mathematical reasoning performance
- reproducibility

The hidden evaluation dataset is expected to differ from public datasets.

---

# 2. Repository Architecture

The repository consists of three conceptual layers.

```
Course Specification
        │
        ▼
Evaluation Harness
        │
        ▼
My Compression Algorithm
```

The evaluation code is infrastructure.

The submission code is where nearly all custom work should happen.

---

# 3. Important Directories

```
submission/
```

Contains my implementation.

Primary file:

```
submission/code.py
```

This is the only file that should require major modifications.

---

```
evaluation/
```

Contains the evaluation harness.

Important files:

- eval_submission.py
- run_eval.py
- common.py
- evaluate_gpqa.py
- evaluate_mmlu_pro.py

These should generally remain unchanged.

---

# 4. Compression Pipeline

The evaluation pipeline is

```
Original HF model
        │
        ▼
convert_from_hf_checkpoint()
        │
        ▼
Compressed artifact
        │
        ▼
convert_to_hf_checkpoint()
        │
        ▼
Restored HF model
        │
        ▼
GPQA + MMLU-Pro evaluation
```

The evaluator never evaluates the compressed representation directly.

It always restores the model first.

---

# 5. Required Submission Interface

The repository requires exactly two functions.

```
convert_from_hf_checkpoint(...)
```

Responsibilities

- load HF model
- compress weights
- save compressed representation

---

```
convert_to_hf_checkpoint(...)
```

Responsibilities

- load compressed representation
- reconstruct original parameter shapes
- create a standard Hugging Face checkpoint

---

# 6. Current Baseline

Current baseline performs

- truncate tensors along last dimension
- save with torch.save()

Checkpoint format

```
compressed.pt

{
    model_name,
    sparsity,
    state_dict
}
```

Restoration

- reload original model
- recover original tensor shapes
- zero-pad truncated dimensions
- load_state_dict(strict=True)
- save_pretrained()

This is only a baseline.

---

# 7. Temporary Files

Local evaluation creates

```
/tmp/eval_submission_xxxxx/

compressed.pt

restored_hf/
```

These are temporary artifacts.

They are NOT the final deliverables.

---

# 8. Restored HF Model

After reconstruction the checkpoint becomes

```
restored_hf/

config.json

generation_config.json

model.safetensors

tokenizer files

...
```

The benchmark evaluates this directory.

---

# 9. Tokenizer

Compression never changes tokenizer.

Evaluation copies tokenizer files from the original model into

```
restored_hf/
```

No tokenizer compression is required.

---

# 10. Hugging Face Submission

Important distinction.

The LOCAL evaluation harness

```
does NOT
```

download models from Hugging Face.

The COURSE specification states that instructors will evaluate using

- uploaded compressed model
- uploaded code.py

Therefore

Local evaluation != Final evaluation.

Need to verify exact upload format before checkpoint submission.

---

# 11. Evaluation Benchmarks

Current public benchmarks

- GPQA Diamond
- MMLU-Pro

Evaluation metrics

- accuracy
- parse rate
- category accuracy (MMLU)

Hidden benchmark

Mathematical reasoning dataset not publicly available.

---

# 12. Project Goal

Develop a compression recipe.

NOT merely

"compress one checkpoint."

Recipe should

- generalize
- be reproducible
- improve over time

---

# 13. Planned Experiment Structure

Instead of editing one large file, organize algorithms.

Suggested structure

```
submission/

code.py

compression/

baseline.py

magnitude.py

wanda.py

sparsegpt.py

gptq.py

awq.py

utils.py
```

code.py should become a thin wrapper.

---

# 14. Research Roadmap

Order of study

1. Magnitude pruning
2. Structured pruning
3. Wanda
4. SparseGPT
5. GPTQ
6. AWQ
7. SmoothQuant
8. Hybrid methods

---

# 15. Calibration Dataset

Preferred calibration dataset

NuminaMath-CoT

Reason

Hidden evaluation focuses on mathematics.

Calibration data should match target domain as closely as possible.

Typical calibration workflow

```
NuminaMath-CoT

↓

sample examples

↓

forward pass

↓

collect activations

↓

compute pruning / quantization statistics
```

---

# 16. Experiment Tracking

Maintain a spreadsheet.

Columns

| Method | Sparsity | Quantization | Model Size | GPQA | MMLU | Notes |
|----------|----------|--------------|------------|------|------|------|

Every experiment should be recorded.

Never rely on memory.

---

# 17. Milestones

Milestone 1

- understand repository
- baseline working
- experiment framework

Milestone 2

- magnitude pruning
- calibration pipeline

Milestone 3

- Wanda

Milestone 4

- SparseGPT

Milestone 5

- GPTQ

Milestone 6

- AWQ

Milestone 7

- hybrid recipe
- hyperparameter tuning
- final checkpoint
- upload to Hugging Face

---

# 18. Files To Read First

Whenever returning to this project

Read in this order

1. PROJECT_NOTES.md
2. submission/code.py
3. evaluation/eval_submission.py
4. evaluation/common.py

Only then continue development.

---

# 19. Things Already Understood

✔ Repository architecture

✔ Compression pipeline

✔ Evaluation flow

✔ Temporary checkpoint generation

✔ Restoration process

✔ Submission interface

✔ Role of tokenizer

✔ Difference between local evaluator and course submission

✔ Importance of calibration

✔ Research roadmap

---

# 20. Things To Remember

- The evaluator restores before benchmarking.
- My work belongs almost entirely inside `submission/code.py`.
- The evaluation code is infrastructure.
- Every new compression method should satisfy the same two-function interface.
- Measure everything.
- Build reusable compression modules instead of one large script.
- Prefer mathematically relevant calibration data.
- Keep experiments reproducible.
- Treat this project as research, not just an implementation assignment.


# 21. Evaluation

The `evaluation/` directory in the starter repository is reference code only.

Development and benchmarking should use a standard evaluation framework (e.g., LM Evaluation Harness) rather than the starter evaluator.

The compression interface (`convert_from_hf_checkpoint` and `convert_to_hf_checkpoint`) remains unchanged, but evaluation should not be optimized specifically for the starter script.