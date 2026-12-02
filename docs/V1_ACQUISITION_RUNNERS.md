# Frozen V1 acquisition runner integration

The exact historical V2 and V3 acquisition runner sources are preserved as
`.py.txt` files under `experiments/v1/acquisition/historical/`. These are
byte-for-byte research records; do not execute them directly. Their original
paths target the historical Drive results tree.

Use the portable launcher to verify the historical model and preprocessing
contracts, or explicitly start a new training run in a separate output tree.
The original V2/V3 scientific calculations, batch checksum checks, optimizer,
selection rule and gradient clipping remain unchanged.

| Configuration | Runner |
|---|---|
| CNN, BiLSTM, U-Net | V2 |
| VECTOR-8, KK-supervised, KK-physics | V3 |

From the repository root, with the ML dependencies installed:

```bash
python -m CARSBench.ml.v1_acquisition_runner \
  --project-root /path/to/frozen/CARSBench_V1 \
  --runner-dir experiments/v1/acquisition/historical \
  --model cnn
```

The default command performs a CPU comparison on the first two samples of the
first source-training batch, with identical initialized weights. It checks the
frozen architecture sources and compares the packaged model's forward output,
preprocessing and objective to the historical runner. It does not update weights
or read test/OOD data. It does not establish historical checkpoint reproduction.

A fresh run can be explicitly requested with `--train --seed 11 --output-dir
/path/to/new/output`. The output directory must not already exist and must be
outside the frozen project tree. Use durable storage for outputs. This wrapper
intentionally does not support resuming historical runs. The exact archived
runner retains its original checkpoint logic. No full training run has been
validated by this integration step.

The original data, frozen protocol directory, architecture sources and original
runner manifests remain required external assets. They must be supplied with
their historical hashes; the public source checkout alone is not sufficient.
The launcher does not use the corrected public data-generation API, because that
would change the historical data. Complete H-domain training, inference,
scoring, result reproduction and corrected MEM are separate release tasks.
