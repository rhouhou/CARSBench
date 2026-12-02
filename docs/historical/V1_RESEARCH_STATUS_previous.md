# CARSBench V1 Research Status

Status date: 2 December 2026

## Research objective

CARSBench V1 is a controlled computational benchmark
for Raman signal retrieval from CARS and BCARS spectra
under physical, acquisition and biochemical domain shifts.

## Completed computational research

- Physics-based spectral simulation and dataset generation.
- Raman reference validation and biochemical modelling.
- CNN, BiLSTM and U-Net retrieval baselines.
- VECTOR-8 and KK-CARSNet benchmarking.
- Acquisition-domain robustness evaluation.
- Biochemical and compound-domain evaluation.
- Independent simulated-generator transfer experiments.
- NRB counterfactual analysis.
- F-window peak recovery and statistical null analysis.
- Scientific evidence consolidation and figure generation.

## Acquisition benchmark

Six retrieval approaches were evaluated using seeds
11, 22 and 33.

The frozen acquisition training protocol used runner V2
for CNN, BiLSTM and U-Net, and runner V3 for VECTOR-8,
KK-supervised and KK-physics.

## Repository synchronization

The computational research has progressed beyond the
previous public software checkpoint.

This update restores the original CNN, BiLSTM and U-Net
implementations and the recovered CNN regression tests.

Additional training, evaluation and statistical analysis
implementations remain under repository integration review.

## Limitations

Conditional domain K results must not be interpreted
as fully independent evidence because of the identified
sample-seed collision.

Independent simulated-generator validation does not
establish generalization to experimentally acquired
BCARS spectra.

Complete end-to-end public reproducibility has not
yet been established.

## Data and artifacts

Frozen datasets, checkpoints, experimental manifests
and scientific outputs are preserved separately.

A public data and benchmark release remains pending.
