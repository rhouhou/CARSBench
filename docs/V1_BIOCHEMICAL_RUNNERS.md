# Historical H biochemical training implementations

The frozen H training used distinct historical engines, not the A acquisition
runners. The exact four source files are preserved as `.py.txt` artifacts in
`experiments/v1/biochemistry/historical/` and verified by SHA-256.

| Configuration | Historical source |
|---|---|
| CNN, BiLSTM | training_engine_v1.py |
| U-Net | training_engine_v2.py |
| VECTOR-8 | training_cell_source.py |
| KK-supervised, KK-physics | kk_original_trainer.py |

The engines differ in training order, gradient clipping, checkpoint schema and
resume granularity. Do not substitute the acquisition runner or a single generic
training loop. In particular, the VECTOR cell has an explicit seed selection
and CUDA requirement, and the KK cell expects notebook-supplied run controls.
The archived cells contain top-level writes and training loops; do not execute
them directly against the frozen historical root.

## Source-only contract probe

From the repository root, with the original private source archive and H
source-training dataset available:

```bash
python -m CARSBench.ml.v1_biochemical_runner \
  --project-root /path/to/frozen/project \
  --source-dir experiments/v1/biochemistry/historical \
  --recovery-archive /path/to/source_recovery.zip
```

This loads only explicitly selected historical helper definitions and verified
architecture sources. It compares two source-training spectra with identical
initialized weights. No optimizer step, checkpoint write, validation or OOD
inference is performed. The H training loaders, state-dictionary interfaces and
loss calculations are checked. This is not a full historical training launcher;
portable isolated full training execution and checkpoint replay remain pending.

The historical H inference adapters must be separately recovered and replayed.
Training input equivalence alone does not establish that the saved H/I/K
predictions used identical input and output conventions.
