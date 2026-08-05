# CS6013 Magnitude-Pruning Submission

This submission is a small research codebase for one evolving compression
recipe. The instructor-facing API remains in `submission/code.py`:

```python
convert_from_hf_checkpoint(model_name, output_path, sparsity)
convert_to_hf_checkpoint(model_name, checkpoint_path, output_path)
```

Those functions only load `CompressionRecipe`, compress, and restore. They
continue to write the evaluator's requested intermediate artifacts under
`/tmp`; the recipe also mirrors completed artifacts into the repository.

## Layout

```text
submission/
├── code.py                 # stable evaluator shim
├── compression/
│   ├── recipe.py           # the single compression pipeline
│   ├── magnitude.py        # current pruning method
│   ├── base.py             # shared result and method types
│   ├── identity.py         # lossless handling of unpruned tensors
│   └── utils.py            # YAML settings and logging
├── calibration/            # usable dataset and activation utilities
├── io/                     # HF loading and persistent checkpoint storage
└── configs/default.yaml    # all recipe settings
```

The current recipe has exactly one transformation: unstructured,
per-tensor magnitude pruning of floating-point tensors with at least the
configured number of dimensions. Vectors, scalars, and non-floating tensors
are copied unchanged. It does not implement quantization or other pruning
methods.

## Recipe evolution

`CompressionRecipe` is the only place that composes steps. Today it invokes
`MagnitudePruner`. Future semester work can add a real, tested step there
without changing `submission/code.py` or the evaluator interface.

## Configuration and reproducibility

Edit `submission/configs/default.yaml` to set the source-model defaults,
dtype, device mapping, pruning settings, storage locations, calibration
provenance, and logging level. The evaluator's `sparsity` argument overrides
the YAML sparsity for that run; the effective value is recorded in metadata.

Run the instructor workflow with:

```bash
python evaluation/eval_submission.py \
  --submission submission/code.py \
  --model Qwen/Qwen3.5-4B
```

## Persistent artifacts

After compression, the evaluator checkpoint is copied to
`models/latest/compressed/checkpoint.pt`. After restoration, the HF directory
is copied to `models/latest/restored/`. `models/latest/metadata.json` records
the timestamp, model, pruning settings and achieved sparsity, checkpoint size,
parameter count, dtype, calibration provenance, package versions, and Git
revision. The YAML file used for the run is copied alongside it.

Starting a new compression archives the prior `models/latest/` directory under
`models/archive/`. Only the five newest archives are retained.

The first fully restored run becomes `models/best/`. Later, if a numeric score
is supplied through the environment variable named by
`storage.performance_score_environment_variable` (by default,
`CS6013_EVALUATION_SCORE`), it replaces the best model only when its score is
higher. This keeps the entry-point API unchanged while allowing a benchmark
runner to make the comparison explicit:

```bash
CS6013_EVALUATION_SCORE=0.42 python evaluation/eval_submission.py \
  --submission submission/code.py --model Qwen/Qwen3.5-4B
```
