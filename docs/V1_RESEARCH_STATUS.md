# CARSBench V1 research status

## Completed historical experiments

- Acquisition and biochemical reconstruction benchmarking.
- Six neural reconstruction configurations.
- External synthetic-generator evaluations.
- NRB and biochemical diagnostic experiments.
- Position-conditioned spectral-window analysis.
- Statistical reconciliation and publication figures.

The complete public reproduction workflow is not yet
available.

## Current validated software

- Residual CNN, BiLSTM and U-Net.
- Historical acquisition and biochemical KKCARSNet.
- VECTOR-8 with verified upstream source and license.
- Checksum-verified classical prCARS interface.
- Frozen peak-scoring primitives.
- Model-specific V1 preprocessing contracts.
- Independent 128-bit public API random streams.

Architecture equivalence has been tested using common
initialized weights. Historical trained-checkpoint replay
remains pending.

## Outstanding scientific work

1. Recover and integrate the exact training runners V2/V3,
   biochemical training, inference and complete evaluation.
2. Resolve legacy preprocessing integration.
3. Repair the five missing historical notebook dependencies.
4. Publish final benchmark results for seeds 11, 22 and 33.
5. Verify the influence of historical seed collisions.
6. Establish NRB-reference mismatch robustness.
7. Validate the actual active V1 biochemical prototypes.
8. Strengthen biochemical OOD evaluation using controlled
   acquisition and chemistry comparisons.
9. Separate observed-region retrieval from spectral completion.
10. Evaluate equal-information and in-domain model controls.
11. Address cross-simulator amplitude-scale confounding.
12. Complete internal paired statistical uncertainty analysis.
13. Assess independently generated dataset replications.
14. Validate classical MEM behavior.
15. Perform clean-install scientific reproducibility testing.

The original datasets, checkpoints and results remain
frozen. Corrected or extended experiments must be
separately identified.

Manuscript preparation is deferred until the scientific
and reproducibility requirements have been addressed.
