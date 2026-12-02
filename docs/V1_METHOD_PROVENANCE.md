# CARSBench V1 recovered scientific methods

These implementations originate from the frozen historical
CARSBench V1 research records.

## KKCARSNet

The acquisition and chemistry implementations differ only
in their frozen source-domain normalization constants.

Both support the supervised and physics-informed training
objectives. The distinction between these objectives is
implemented by the training runner, not by separate
network architectures.

Historical architecture source SHA-256:

- Acquisition: `ced0d30a53e8cb396df441d6c2a403fe3aa0b22858cc2ea08166d1d9c82de897`
- Chemistry: `3932fe916f6752cfa3174d47f45ea7b8c937f49d694351eda2290cb7281a8228`

## Peak-scoring primitives

The functions `detect_peaks`, `match_peaks`, and
`peak_scores` were extracted from the frozen evaluator.

Historical evaluator SHA-256:

`b1920071197b8b88ed5d785ca8bbdcd4423b111bd2161324f7b1bd4ee072319c`

The original evaluation workflow used reference-derived
prominence thresholds, minimum peak separation of
10 cm^-1, and greedy one-to-one matching within 8 cm^-1.

The empty-reference and empty-prediction case returns
precision, recall and F1 equal to one, following the
original evaluator.

The imported primitives do not execute historical
Colab evaluation operations.

## Scope

This integration restores model and metric primitives.
It does not yet restore the complete training, inference,
scoring or diagnostic experiment runners.

Historical source checksums identify the original
implementations, not the formatted repository copies.
