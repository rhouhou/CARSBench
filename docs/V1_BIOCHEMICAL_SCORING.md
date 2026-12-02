# Frozen V1 biochemical scoring

`CARSBench.benchmark.v1_scoring` consolidates the identical numerical scoring
conventions of historical H/I/K notebook cells 436, 438 and 442. It uses
the previously restored peak primitives, physical float32 spectra and float64
error/correlation arithmetic. Targets define the prominence threshold for
scoring only; never use test targets for inference or tuning. Normalized MSE
is divided by the squared training-source target SD. Physical RMSE is averaged
per spectrum, and peak F1 is micro-aggregated from summed TP, FP and FN.

The scorer returns samplewise dictionaries and a seed-level summary. Input
IDs must align exactly. Constant spectra are rejected, as in the original
protocol. This module does not load checkpoints or perform inference. Domain
K remains a conditional secondary evaluation.

The integration audit separately checks the original scoring-completion
manifests, frozen prediction files, target batches, samplewise scoring
records and per-seed tables. Replaying saved predictions is not equivalent to
full trained-model inference reproduction. The source-validation provenance
check is kept distinct from test scoring.

Historical cell 436 SHA-256: `55ed4652100fa3b716b5d2440b514c2a265b3eccfc6edd70a4f45bab7de8188f`

Historical cell 438 SHA-256: `e0d65c86b41ebd99e7399af33ec319b2a5e2c873ce2d73b429c71ef7f34c627b`

Historical cell 442 SHA-256: `8669e3bd53a5fbc65eac8fefeba4dd898ed8a416b80011c9e0833f35f908edf6`
